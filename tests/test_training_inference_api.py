"""API integration tests for Stage 5 model listing, training, artifact lookup, and prediction."""

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from backend.core.config import Settings
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Provide a TestClient backed by isolated temporary upload and artifact directories."""
    test_settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        artifact_dir=str(tmp_path / "artifacts"),
        max_upload_mb=5,
    )
    app = create_app(settings=test_settings)
    return TestClient(app)


def _upload_classification_csv(client: TestClient) -> str:
    rng = np.random.default_rng(42)
    rows = 45
    x1 = rng.normal(size=rows)
    x2 = rng.uniform(10.0, 100.0, size=rows)
    region = np.where(x1 > 0, "north", "south")
    label = np.where((x1 + (x2 - 55.0) / 40.0) > 0, "approved", "declined")
    df = pd.DataFrame(
        {
            "customer_id": [f"cust_{i:03d}" for i in range(rows)],
            "score": x1,
            "income": x2,
            "region": region,
            "decision": label,
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("cls.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    return resp.json()["dataset_id"]


def _upload_regression_csv(client: TestClient) -> str:
    rng = np.random.default_rng(99)
    rows = 45
    sqft = rng.uniform(800.0, 3200.0, size=rows)
    rooms = rng.integers(1, 6, size=rows)
    zone = rng.choice(["A", "B", "C"], size=rows)
    price = 40000.0 + sqft * 130.0 + rooms * 10000.0 + rng.normal(0.0, 4000.0, size=rows)
    df = pd.DataFrame(
        {
            "sqft": sqft,
            "rooms": rooms,
            "zone": zone,
            "price": price,
        }
    )
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    resp = client.post(
        "/api/datasets/upload",
        files={"file": ("reg.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    return resp.json()["dataset_id"]


def test_list_models_endpoint(client: TestClient) -> None:
    both = client.get("/api/models")
    assert both.status_code == 200
    both_json = both.json()
    assert len(both_json["by_task"]["classification"]) >= 5
    assert len(both_json["by_task"]["regression"]) >= 5

    cls_only = client.get("/api/models", params={"task_type": "classification"})
    assert cls_only.status_code == 200
    assert cls_only.json()["task_type"] == "classification"
    assert len(cls_only.json()["models"]) >= 5

    reg_only = client.get("/api/models", params={"task_type": "regression"})
    assert reg_only.status_code == 200
    assert reg_only.json()["task_type"] == "regression"

    invalid = client.get("/api/models", params={"task_type": "clustering"})
    assert invalid.status_code == 422
    assert invalid.json()["error_code"] == "validation_error"


def test_single_model_train_lookup_and_predict_classification_and_regression(
    client: TestClient,
) -> None:
    cls_id = _upload_classification_csv(client)
    single_cls = client.post(
        "/api/train/single",
        json={
            "dataset_id": cls_id,
            "target_column": "decision",
            "task_type": "classification",
            "model_key": "random_forest",
            "test_size": 0.2,
        },
    )
    assert single_cls.status_code == 200, single_cls.text
    cls_data = single_cls.json()
    cls_model_id = cls_data["model_id"]
    assert cls_data["mode"] == "single"
    assert cls_data["evaluation"]["training_time_sec"] >= 0
    assert cls_data["evaluation"]["metrics"]["accuracy"] is not None
    assert "confusion_matrix" in cls_data["evaluation"]["charts"]
    assert [f["name"] for f in cls_data["feature_schema"]] == ["score", "income", "region"]

    # Artifact metadata lookup
    meta_resp = client.get(f"/api/models/{cls_model_id}")
    assert meta_resp.status_code == 200
    assert meta_resp.json()["model_key"] == "random_forest"
    assert len(meta_resp.json()["feature_schema"]) == 3

    # Custom single-row inference (valid, missing optional numeric, unseen category)
    pred_cls = client.post(
        "/api/predict",
        json={
            "model_id": cls_model_id,
            "features": {"score": None, "income": 90000.0, "region": "west_unseen"},
        },
    )
    assert pred_cls.status_code == 200, pred_cls.text
    pred_cls_json = pred_cls.json()
    assert pred_cls_json["prediction"] in {"approved", "declined"}
    assert pred_cls_json["probabilities"] is not None

    # Regression single model flow
    reg_id = _upload_regression_csv(client)
    single_reg = client.post(
        "/api/train/single",
        json={
            "dataset_id": reg_id,
            "target_column": "price",
            "task_type": "regression",
            "model_key": "ridge",
        },
    )
    assert single_reg.status_code == 200, single_reg.text
    reg_data = single_reg.json()
    reg_model_id = reg_data["model_id"]
    assert reg_data["evaluation"]["metrics"]["r2"] is not None
    assert "actual_vs_predicted" in reg_data["evaluation"]["charts"]

    pred_reg = client.post(
        "/api/predict",
        json={
            "model_id": reg_model_id,
            "features": {"sqft": 2000.0, "rooms": 3, "zone": "B"},
        },
    )
    assert pred_reg.status_code == 200, pred_reg.text
    assert isinstance(pred_reg.json()["prediction"], float)
    assert pred_reg.json()["probabilities"] is None


def test_all_models_train_and_best_model_predict_both_tasks(client: TestClient) -> None:
    cls_id = _upload_classification_csv(client)
    all_cls = client.post(
        "/api/train/all",
        json={
            "dataset_id": cls_id,
            "target_column": "decision",
            "task_type": "classification",
        },
    )
    assert all_cls.status_code == 200, all_cls.text
    cls_body = all_cls.json()
    assert cls_body["mode"] == "all_best"
    assert cls_body["comparison"]["total_training_time_sec"] >= 0
    assert cls_body["comparison"]["leaderboard"][0]["training_time_sec"] >= 0
    assert len(cls_body["comparison"]["leaderboard"]) == 6
    assert cls_body["comparison"]["leaderboard"][0]["rank"] == 1
    assert "primary_scores" in cls_body["comparison"]["comparison_chart"]

    pred_best_cls = client.post(
        "/api/predict",
        json={
            "model_id": cls_body["best_model_id"],
            "features": {"score": 1.2, "income": 75000.0, "region": "north"},
        },
    )
    assert pred_best_cls.status_code == 200
    assert pred_best_cls.json()["prediction"] in {"approved", "declined"}

    reg_id = _upload_regression_csv(client)
    all_reg = client.post(
        "/api/train/all",
        json={
            "dataset_id": reg_id,
            "target_column": "price",
            "task_type": "regression",
        },
    )
    assert all_reg.status_code == 200, all_reg.text
    reg_body = all_reg.json()
    assert len(reg_body["comparison"]["leaderboard"]) == 6
    assert reg_body["comparison"]["leaderboard"][0]["rank"] == 1

    pred_best_reg = client.post(
        "/api/predict",
        json={
            "model_id": reg_body["best_model_id"],
            "features": {"sqft": 1800.0, "rooms": 4, "zone": "A"},
        },
    )
    assert pred_best_reg.status_code == 200
    assert isinstance(pred_best_reg.json()["prediction"], float)


def test_training_lookup_and_prediction_error_cases(client: TestClient) -> None:
    cls_id = _upload_classification_csv(client)

    # Unknown dataset_id -> 404
    missing_ds = client.post(
        "/api/train/single",
        json={
            "dataset_id": "0123456789abcdef",
            "target_column": "decision",
            "task_type": "classification",
            "model_key": "random_forest",
        },
    )
    assert missing_ds.status_code == 404
    assert missing_ds.json()["error_code"] == "dataset_not_found"

    # Unknown model_key -> 400
    bad_model = client.post(
        "/api/train/single",
        json={
            "dataset_id": cls_id,
            "target_column": "decision",
            "task_type": "classification",
            "model_key": "xgboost_magic",
        },
    )
    assert bad_model.status_code == 400
    assert bad_model.json()["error_code"] == "invalid_model_key"

    # Invalid target column -> 400
    bad_target = client.post(
        "/api/train/all",
        json={
            "dataset_id": cls_id,
            "target_column": "missing_col",
            "task_type": "classification",
        },
    )
    assert bad_target.status_code == 400
    assert bad_target.json()["error_code"] == "invalid_target_column"

    # Incompatible task override (regression on string target) -> 400
    bad_task = client.post(
        "/api/train/all",
        json={
            "dataset_id": cls_id,
            "target_column": "decision",
            "task_type": "regression",
        },
    )
    assert bad_task.status_code == 400
    assert bad_task.json()["error_code"] == "invalid_task_override"

    # Out-of-range test_size -> 422
    bad_split = client.post(
        "/api/train/single",
        json={
            "dataset_id": cls_id,
            "target_column": "decision",
            "task_type": "classification",
            "model_key": "random_forest",
            "test_size": 0.9,
        },
    )
    assert bad_split.status_code == 422
    assert bad_split.json()["error_code"] == "validation_error"

    # Unknown model_id on GET /api/models/{model_id} and POST /api/predict -> 404
    missing_lookup = client.get("/api/models/0123456789abcdef")
    assert missing_lookup.status_code == 404
    assert missing_lookup.json()["error_code"] == "model_not_found"

    missing_pred = client.post(
        "/api/predict",
        json={"model_id": "0123456789abcdef", "features": {"score": 1.0}},
    )
    assert missing_pred.status_code == 404
    assert missing_pred.json()["error_code"] == "model_not_found"

    # Empty features dict -> 422
    empty_pred = client.post(
        "/api/predict",
        json={"model_id": "0123456789abcdef", "features": {}},
    )
    assert empty_pred.status_code == 422
    assert empty_pred.json()["error_code"] == "validation_error"

    # Invalid numeric value on valid trained model -> 400
    trained = client.post(
        "/api/train/single",
        json={
            "dataset_id": cls_id,
            "target_column": "decision",
            "task_type": "classification",
            "model_key": "logistic_regression",
        },
    )
    model_id = trained.json()["model_id"]
    bad_feature = client.post(
        "/api/predict",
        json={"model_id": model_id, "features": {"score": "abc", "income": 50000}},
    )
    assert bad_feature.status_code == 400
    assert bad_feature.json()["error_code"] == "invalid_feature_value"

    # Invalid model_id format -> 400
    bad_id = client.get("/api/models/invalid!id")
    assert bad_id.status_code == 400
    assert bad_id.json()["error_code"] == "invalid_model_id"

    # Omitted categorical/numeric features + extra unknown keys handled safely
    partial_pred = client.post(
        "/api/predict",
        json={
            "model_id": model_id,
            "features": {"income": 70000, "extra_ignored_key": "ignored"},
        },
    )
    assert partial_pred.status_code == 200
    assert partial_pred.json()["prediction"] in {"approved", "declined"}


def test_manual_task_override_and_custom_test_size_flow(client: TestClient) -> None:
    rng = np.random.default_rng(11)
    rows = 40
    x = rng.normal(size=rows)
    rating = rng.integers(1, 5, size=rows)
    df = pd.DataFrame({"feature_a": x, "rating": rating})
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("override.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
    )
    assert up.status_code == 200
    ds_id = up.json()["dataset_id"]
    assert up.json()["target_analysis"]["suggested_task"] == "classification"

    # Override integer target to regression and train with test_size=0.25
    tgt = client.post(
        f"/api/datasets/{ds_id}/target",
        json={"target_column": "rating", "task_type_override": "regression"},
    )
    assert tgt.status_code == 200 and tgt.json()["is_overridden"] is True

    train_resp = client.post(
        "/api/train/single",
        json={
            "dataset_id": ds_id,
            "target_column": "rating",
            "task_type": "regression",
            "model_key": "linear_regression",
            "test_size": 0.25,
        },
    )
    assert train_resp.status_code == 200, train_resp.text
    body = train_resp.json()
    assert body["task_type"] == "regression"
    assert body["evaluation"]["test_rows"] == 10
