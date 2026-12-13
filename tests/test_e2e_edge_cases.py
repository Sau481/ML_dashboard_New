"""Comprehensive Stage 9 end-to-end edge-case, messy-data, and security regression tests."""

from io import BytesIO
import json
from pathlib import Path
import zipfile

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from backend.core.config import Settings
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Provide an isolated TestClient backed by temporary runtime folders."""
    test_settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        artifact_dir=str(tmp_path / "artifacts"),
        max_upload_mb=1,
    )
    app = create_app(settings=test_settings)
    return TestClient(app)


def _assert_strict_json(payload: dict) -> None:
    """Assert payload serializes with allow_nan=False (no raw NaN or Inf)."""
    json.dumps(payload, allow_nan=False)


def test_multiclass_classification_and_sparse_class_e2e(client: TestClient) -> None:
    rng = np.random.default_rng(17)
    rows = 48
    x1 = rng.normal(size=rows)
    x2 = rng.uniform(0.0, 50.0, size=rows)
    tiers = np.where(x1 < -0.4, "low", np.where(x1 > 0.4, "high", "mid"))
    df = pd.DataFrame({"x1": x1, "x2": x2, "tier": tiers})
    # Make 1 sparse class sample to verify random-split fallback + zero-division safety
    df.loc[0, "tier"] = "ultra_rare"

    up = client.post(
        "/api/datasets/upload",
        files={"file": ("multi.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    ds_id = up.json()["dataset_id"]

    single = client.post(
        "/api/train/single",
        json={
            "dataset_id": ds_id,
            "target_column": "tier",
            "task_type": "classification",
            "model_key": "random_forest",
        },
    )
    assert single.status_code == 200, single.text
    s_json = single.json()
    _assert_strict_json(s_json)
    ev = s_json["evaluation"]
    assert ev["split_strategy"] == "random"
    assert ev["charts"]["roc_curve"] is None
    assert len(ev["charts"]["confusion_matrix"]["labels"]) == 4
    assert len(ev["charts"]["confusion_matrix"]["matrix"]) == 4
    assert len(ev["charts"]["class_metrics"]["precision"]) == 4

    all_m = client.post(
        "/api/train/all",
        json={"dataset_id": ds_id, "target_column": "tier", "task_type": "classification"},
    )
    assert all_m.status_code == 200, all_m.text
    a_json = all_m.json()
    _assert_strict_json(a_json)
    assert a_json["comparison"]["total_training_time_sec"] >= 0

    pred = client.post(
        "/api/predict",
        json={"model_id": a_json["best_model_id"], "features": {"x1": 1.5, "x2": 25.0}},
    )
    assert pred.status_code == 200
    p_json = pred.json()
    _assert_strict_json(p_json)
    assert p_json["prediction"] in {"low", "mid", "high", "ultra_rare"}
    if p_json["probabilities"] is not None:
        assert pytest.approx(sum(p_json["probabilities"].values()), abs=1e-4) == 1.0


def test_messy_mixed_dataset_and_special_xss_headers(client: TestClient) -> None:
    rng = np.random.default_rng(2026)
    rows = 36
    x = rng.normal(size=rows)
    df = pd.DataFrame(
        {
            "customer_id": [f"id_{i}" for i in range(rows)],
            "const_col": ["fixed"] * rows,
            "all_null": [np.nan] * rows,
            "created_at": pd.date_range("2026-01-01", periods=rows, freq="D").astype(str),
            "Price ($)": x * 100.0 + 500.0,
            "<img src=x onerror=alert(1)>": np.where(x > 0, "<script>hi</script>", "safe & sound"),
            "is_vip": [True if i % 2 == 0 else False for i in range(rows)],
            "target": np.where(x > 0, "yes", "no"),
        }
    )
    df["created_at"] = pd.to_datetime(df["created_at"])
    df.loc[1, "Price ($)"] = np.inf
    df.loc[2, "Price ($)"] = np.nan
    df.loc[3, "<img src=x onerror=alert(1)>"] = np.nan
    df.loc[4, "target"] = np.nan

    buf = BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")

    up = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "messy.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert up.status_code == 200, up.text
    up_json = up.json()
    _assert_strict_json(up_json)
    assert "all_null" not in up_json["columns"]
    ds_id = up_json["dataset_id"]

    train = client.post(
        "/api/train/single",
        json={
            "dataset_id": ds_id,
            "target_column": "target",
            "task_type": "classification",
            "model_key": "logistic_regression",
        },
    )
    assert train.status_code == 200, train.text
    t_json = train.json()
    _assert_strict_json(t_json)
    dropped = set(t_json["evaluation"]["dropped_feature_columns"])
    assert {"customer_id", "const_col", "created_at"}.issubset(dropped)

    pred = client.post(
        "/api/predict",
        json={
            "model_id": t_json["model_id"],
            "features": {
                "Price ($)": 550.0,
                "<img src=x onerror=alert(1)>": "<script>hi</script>",
                "is_vip": "True",
            },
        },
    )
    assert pred.status_code == 200
    assert pred.json()["prediction"] in {"yes", "no"}

    # Boolean passed to numeric field must be rejected cleanly
    bool_num = client.post(
        "/api/predict",
        json={"model_id": t_json["model_id"], "features": {"Price ($)": True}},
    )
    assert bool_num.status_code == 400
    assert bool_num.json()["error_code"] == "invalid_feature_value"


def test_single_feature_tiny_and_all_filtered_datasets(client: TestClient) -> None:
    # Single feature + 1 target succeeds
    single_feat_csv = (
        "x,y\n"
        "1.0,10.0\n2.0,20.0\n3.0,30.0\n4.0,40.0\n"
        "5.0,50.0\n6.0,60.0\n7.0,70.0\n8.0,80.0\n"
    ).encode("utf-8")
    up1 = client.post(
        "/api/datasets/upload",
        files={"file": ("single_feat.csv", single_feat_csv, "text/csv")},
    )
    assert up1.status_code == 200
    tr1 = client.post(
        "/api/train/single",
        json={
            "dataset_id": up1.json()["dataset_id"],
            "target_column": "y",
            "task_type": "regression",
            "model_key": "linear_regression",
        },
    )
    assert tr1.status_code == 200
    _assert_strict_json(tr1.json())

    # Tiny dataset (3 rows -> uploads cleanly, training returns 400 insufficient_rows_for_training)
    tiny_csv = b"x,y\n1,a\n2,b\n3,a\n"
    up_tiny = client.post(
        "/api/datasets/upload",
        files={"file": ("tiny.csv", tiny_csv, "text/csv")},
    )
    assert up_tiny.status_code == 200
    tr_tiny = client.post(
        "/api/train/single",
        json={
            "dataset_id": up_tiny.json()["dataset_id"],
            "target_column": "y",
            "task_type": "classification",
            "model_key": "decision_tree",
        },
    )
    assert tr_tiny.status_code == 400
    assert tr_tiny.json()["error_code"] == "insufficient_rows_for_training"

    # Dataset where ALL features are constant or ID-like -> clean 400 no_usable_features
    rows = 25
    df_no_feat = pd.DataFrame(
        {
            "user_id": [f"usr_{i}" for i in range(rows)],
            "constant": ["same"] * rows,
            "target": ["a" if i % 2 == 0 else "b" for i in range(rows)],
        }
    )
    up_nf = client.post(
        "/api/datasets/upload",
        files={"file": ("no_feat.csv", df_no_feat.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up_nf.status_code == 200
    tr_nf = client.post(
        "/api/train/all",
        json={
            "dataset_id": up_nf.json()["dataset_id"],
            "target_column": "target",
            "task_type": "classification",
        },
    )
    assert tr_nf.status_code == 400
    assert tr_nf.json()["error_code"] == "no_usable_features"


def test_duplicate_excel_headers_and_latin1_csv(client: TestClient) -> None:
    # Latin-1 encoded CSV with accented characters
    latin_text = "city,notes,target\nSão Paulo,café,1\nMünchen,naïve,0\nZürich,résumé,1\nParís,crème,0\n"
    up_lat = client.post(
        "/api/datasets/upload",
        files={"file": ("latin1.csv", latin_text.encode("latin-1"), "text/csv")},
    )
    assert up_lat.status_code == 200
    _assert_strict_json(up_lat.json())

    # Excel with duplicate headers (via openpyxl directly so pandas doesn't mangle before upload)
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["val", " val ", "target"])
    for i in range(10):
        ws.append([i, i * 2, "yes" if i % 2 == 0 else "no"])
    buf = BytesIO()
    wb.save(buf)

    up_dup = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "dup.xlsx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert up_dup.status_code == 200
    assert up_dup.json()["columns"] == ["val", "val_2", "target"]

    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.append(["val", "val", "target"])
    for i in range(10):
        ws2.append([i, i * 2, "yes" if i % 2 == 0 else "no"])
    buf2 = BytesIO()
    wb2.save(buf2)

    up_raw_dup = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "dup_raw.xlsx",
                buf2.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert up_raw_dup.status_code == 200
    raw_cols = up_raw_dup.json()["columns"]
    assert len(raw_cols) == 3
    assert len(set(raw_cols)) == 3


def test_regression_negative_r2_and_zero_variance_residuals(client: TestClient) -> None:
    # Constant target values in test or noisy inverted signal -> negative R2 & zero-variance residuals
    df_const_y = pd.DataFrame(
        {
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "y": [50.0] * 10,
        }
    )
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("const_y.csv", df_const_y.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    tr = client.post(
        "/api/train/single",
        json={
            "dataset_id": up.json()["dataset_id"],
            "target_column": "y",
            "task_type": "regression",
            "model_key": "linear_regression",
        },
    )
    assert tr.status_code == 200, tr.text
    t_json = tr.json()
    _assert_strict_json(t_json)
    assert t_json["evaluation"]["charts"]["residual_histogram"] is not None

    # Noisy regression producing negative R2
    rng = np.random.default_rng(9)
    df_neg = pd.DataFrame({"x": np.arange(30, dtype=float), "y": rng.normal(0, 100, size=30)})
    up2 = client.post(
        "/api/datasets/upload",
        files={"file": ("neg_r2.csv", df_neg.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    all_reg = client.post(
        "/api/train/all",
        json={"dataset_id": up2.json()["dataset_id"], "target_column": "y", "task_type": "regression"},
    )
    assert all_reg.status_code == 200
    _assert_strict_json(all_reg.json())


def test_security_path_traversal_corrupt_files_and_malformed_requests(client: TestClient) -> None:
    # Path traversal & null-byte attempts
    for bad_id in ("..%2F..%2Fetc%2Fpasswd", "..\\secret", "abc%00def", "a" * 64):
        r_ds = client.post(f"/api/datasets/{bad_id}/target", json={"target_column": "y"})
        assert r_ds.status_code in (400, 404)
        assert "error_code" in r_ds.json()

        r_m = client.get(f"/api/models/{bad_id}")
        assert r_m.status_code in (400, 404)
        assert "error_code" in r_m.json()

    # Binary garbage renamed to .csv -> clean 400 corrupt_csv
    binary_fake_csv = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x01,\x02,\x03\n"
    r_bin = client.post(
        "/api/datasets/upload",
        files={"file": ("fake.csv", binary_fake_csv, "text/csv")},
    )
    assert r_bin.status_code == 400
    assert r_bin.json()["error_code"] == "corrupt_csv"

    # Valid zip file missing Excel XML -> clean 400 corrupt_excel (not 500 KeyError)
    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr("not_excel.txt", "corrupted contents")
    r_zip = client.post(
        "/api/datasets/upload",
        files={"file": ("broken.xlsx", zip_buf.getvalue(), "application/octet-stream")},
    )
    assert r_zip.status_code == 400
    assert r_zip.json()["error_code"] == "corrupt_excel"

    # Header-only CSV -> clean 400 insufficient_dataset_shape
    r_hdr = client.post(
        "/api/datasets/upload",
        files={"file": ("header_only.csv", b"col1,col2\n", "text/csv")},
    )
    assert r_hdr.status_code == 400
    assert r_hdr.json()["error_code"] == "insufficient_dataset_shape"

    # Malformed JSON body -> uniform 422 validation_error
    r_bad_json = client.post(
        "/api/predict",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_json.status_code == 422
    assert r_bad_json.json()["error_code"] == "validation_error"
