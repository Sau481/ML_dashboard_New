"""Automated tests for Stage 3 dataset upload, profiling, and target analysis."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from backend.core.config import Settings
from backend.main import create_app


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    """Provide a TestClient backed by isolated temporary runtime directories."""
    test_settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        artifact_dir=str(tmp_path / "artifacts"),
        max_upload_mb=1,
    )
    app = create_app(settings=test_settings)
    return TestClient(app)


def test_upload_csv_profiles_and_defaults_to_last_column(client: TestClient) -> None:
    csv_bytes = (
        "age,income,subscribed,rating,segment\n"
        "25,50000.5,true,1,A\n"
        "32,,false,2,B\n"
        "45,inf,true,1,A\n"
        "29,61000.0,false,3,C\n"
        "51,72000.0,true,2,B\n"
    ).encode("utf-8")

    response = client.post(
        "/api/datasets/upload",
        files={"file": ("customers.csv", csv_bytes, "text/csv")},
    )
    assert response.status_code == 200
    data = response.json()

    assert data["filename"] == "customers.csv"
    assert data["row_count"] == 5
    assert data["column_count"] == 5
    assert data["default_target"] == "segment"
    assert data["target_analysis"]["target_column"] == "segment"
    assert data["target_analysis"]["suggested_task"] == "classification"
    assert data["target_analysis"]["selected_task"] == "classification"
    assert data["target_analysis"]["can_override_to_regression"] is False

    # Verify NaN and Inf were sanitized cleanly for JSON
    assert data["preview_rows"][1]["income"] is None
    assert data["preview_rows"][2]["income"] is None

    profiles = {p["name"]: p for p in data["profiles"]}
    assert profiles["age"]["semantic_type"] == "numeric"
    assert profiles["subscribed"]["semantic_type"] == "boolean"
    assert profiles["segment"]["semantic_type"] == "categorical"


def test_upload_xlsx_and_regression_suggestion(client: TestClient) -> None:
    df = pd.DataFrame(
        {
            "sqft": [1200, 1500, 1800, 2100, 2500, 3000],
            "bedrooms": [2, 3, 3, 4, 4, 5],
            "neighborhood": ["North", "East", "West", "North", "South", "East"],
            "price": [210500.5, 265000.0, 310250.75, 375000.0, 440100.25, 525000.0],
        }
    )
    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine="openpyxl")

    response = client.post(
        "/api/datasets/upload",
        files={
            "file": (
                "housing.xlsx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert data["default_target"] == "price"
    assert data["target_analysis"]["suggested_task"] == "regression"
    assert data["target_analysis"]["numeric_summary"]["min"] == 210500.5


def test_target_change_and_manual_override(client: TestClient) -> None:
    csv_bytes = (
        "feature_x,rating,score\n"
        "1.1,1,10.5\n"
        "2.2,2,21.3\n"
        "3.3,1,15.7\n"
        "4.4,3,30.2\n"
        "5.5,2,25.9\n"
        "6.6,1,18.4\n"
        "7.7,3,35.1\n"
        "8.8,2,28.6\n"
        "9.9,1,19.2\n"
        "10.0,2,24.0\n"
    ).encode("utf-8")

    upload_resp = client.post(
        "/api/datasets/upload",
        files={"file": ("ratings.csv", csv_bytes, "text/csv")},
    )
    assert upload_resp.status_code == 200
    dataset_id = upload_resp.json()["dataset_id"]

    # Switch target to low-cardinality integer 'rating' -> suggests classification with ambiguity warning
    target_resp = client.post(
        f"/api/datasets/{dataset_id}/target",
        json={"target_column": "rating"},
    )
    assert target_resp.status_code == 200
    target_data = target_resp.json()
    assert target_data["suggested_task"] == "classification"
    assert target_data["is_overridden"] is False
    assert any("Ambiguous" in w for w in target_data["warnings"])

    # Switching to all-unique numeric feature_x suggests regression
    reg_resp = client.post(
        f"/api/datasets/{dataset_id}/target",
        json={"target_column": "feature_x"},
    )
    assert reg_resp.status_code == 200
    assert reg_resp.json()["suggested_task"] == "regression"

    # Manually override 'rating' to regression
    override_resp = client.post(
        f"/api/datasets/{dataset_id}/target",
        json={"target_column": "rating", "task_type_override": "regression"},
    )
    assert override_resp.status_code == 200
    override_data = override_resp.json()
    assert override_data["suggested_task"] == "classification"
    assert override_data["selected_task"] == "regression"
    assert override_data["is_overridden"] is True


def test_invalid_task_override_rejected(client: TestClient) -> None:
    csv_bytes = (
        "x,label\n"
        "1,cat\n"
        "2,dog\n"
        "3,cat\n"
    ).encode("utf-8")
    upload_resp = client.post(
        "/api/datasets/upload",
        files={"file": ("pets.csv", csv_bytes, "text/csv")},
    )
    dataset_id = upload_resp.json()["dataset_id"]

    resp = client.post(
        f"/api/datasets/{dataset_id}/target",
        json={"target_column": "label", "task_type_override": "regression"},
    )
    assert resp.status_code == 400
    assert resp.json()["error_code"] == "invalid_task_override"


def test_target_warnings_for_missing_and_single_class(client: TestClient) -> None:
    csv_bytes = (
        "x,constant_col\n"
        "1,only_one\n"
        "2,\n"
        "3,only_one\n"
    ).encode("utf-8")
    upload_resp = client.post(
        "/api/datasets/upload",
        files={"file": ("single_class.csv", csv_bytes, "text/csv")},
    )
    assert upload_resp.status_code == 200
    warnings = upload_resp.json()["target_analysis"]["warnings"]
    assert any("missing value" in w for w in warnings)
    assert any("only 1 unique value" in w for w in warnings)


def test_upload_error_cases(client: TestClient) -> None:
    # Unsupported file extension
    bad_ext = client.post(
        "/api/datasets/upload",
        files={"file": ("notes.txt", b"hello,world\n1,2\n", "text/plain")},
    )
    assert bad_ext.status_code == 400
    assert bad_ext.json()["error_code"] == "unsupported_file_type"

    # Empty 0-byte file
    empty_file = client.post(
        "/api/datasets/upload",
        files={"file": ("empty.csv", b"", "text/csv")},
    )
    assert empty_file.status_code == 400
    assert empty_file.json()["error_code"] == "empty_file"

    # Corrupted Excel file
    corrupt_xlsx = client.post(
        "/api/datasets/upload",
        files={"file": ("bad.xlsx", b"not-a-valid-zip-excel", "application/octet-stream")},
    )
    assert corrupt_xlsx.status_code == 400
    assert corrupt_xlsx.json()["error_code"] == "corrupt_excel"

    # Insufficient shape (only 1 column)
    one_col = client.post(
        "/api/datasets/upload",
        files={"file": ("one_col.csv", b"col1\n1\n2\n3\n", "text/csv")},
    )
    assert one_col.status_code == 400
    assert one_col.json()["error_code"] == "insufficient_dataset_shape"

    # Exceeds 1 MB test limit
    oversized = client.post(
        "/api/datasets/upload",
        files={"file": ("big.csv", b"a,b\n" + (b"1,2\n" * 300000), "text/csv")},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error_code"] == "file_too_large"


def test_target_endpoint_missing_dataset_and_invalid_column(client: TestClient) -> None:
    not_found = client.post(
        "/api/datasets/0123456789abcdef/target",
        json={"target_column": "y"},
    )
    assert not_found.status_code == 404
    assert not_found.json()["error_code"] == "dataset_not_found"

    bad_id = client.post(
        "/api/datasets/not-valid-id!/target",
        json={"target_column": "y"},
    )
    assert bad_id.status_code == 400
    assert bad_id.json()["error_code"] == "invalid_dataset_id"

    csv_bytes = b"a,b\n1,2\n3,4\n"
    up = client.post(
        "/api/datasets/upload",
        files={"file": ("valid.csv", csv_bytes, "text/csv")},
    )
    dataset_id = up.json()["dataset_id"]

    bad_col = client.post(
        f"/api/datasets/{dataset_id}/target",
        json={"target_column": "nonexistent"},
    )
    assert bad_col.status_code == 400
    assert bad_col.json()["error_code"] == "invalid_target_column"
