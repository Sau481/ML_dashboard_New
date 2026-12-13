"""Unit and integration tests for Stage 4 preprocessing, registry, evaluation, and Joblib artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from backend.core.config import Settings
from backend.core.errors import AppError
from backend.ml.inference import predict_from_bundle
from backend.ml.preprocessing import prepare_train_test_data
from backend.ml.registry import ModelSpec, get_model_spec, list_models
from backend.ml.trainer import run_all_models, run_single_model
from backend.services.artifact_service import ArtifactService


def _make_classification_df(rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    x1 = rng.normal(loc=0.0, scale=1.0, size=rows)
    x2 = rng.uniform(10.0, 100.0, size=rows)
    city = np.where(x1 > 0, "NYC", "LA")
    active = np.where(x2 > 55, True, False)
    target = np.where((x1 + (x2 - 55) / 50.0) > 0, "approved", "declined")

    df = pd.DataFrame(
        {
            "user_id": [f"usr_{i:04d}" for i in range(rows)],
            "constant_col": ["same"] * rows,
            "all_missing": [np.nan] * rows,
            "score": x1,
            "income": x2,
            "city": city,
            "active": active,
            "decision": target,
        }
    )
    # Inject missing values & infinity in features and 2 missing target rows
    df.loc[0, "score"] = np.nan
    df.loc[1, "score"] = np.inf
    df.loc[2, "city"] = np.nan
    df.loc[3, "decision"] = np.nan
    df.loc[4, "decision"] = np.nan
    return df


def _make_regression_df(rows: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    sqft = rng.uniform(800, 3200, size=rows)
    rooms = rng.integers(1, 6, size=rows)
    zone = rng.choice(["north", "south", "east"], size=rows)
    noise = rng.normal(0, 5000, size=rows)
    price = 50000 + sqft * 140 + rooms * 12000 + noise
    return pd.DataFrame(
        {
            "sqft": sqft,
            "rooms": rooms,
            "zone": zone,
            "price": price,
        }
    )


class _BrokenEstimator(BaseEstimator):
    """Test double estimator that raises during fit."""

    def fit(self, X, y):  # noqa: N803
        raise RuntimeError("Simulated solver divergence")


def test_leakage_free_preprocessing_and_feature_filtering() -> None:
    df = _make_classification_df(rows=40)
    prepared = prepare_train_test_data(
        df=df,
        target_column="decision",
        task_type="classification",
        test_size=0.2,
        random_state=42,
    )

    assert prepared.dropped_target_rows == 2
    assert prepared.split_strategy == "stratified"
    assert set(prepared.dropped_feature_columns) == {"user_id", "constant_col", "all_missing"}
    assert set(prepared.numeric_features) == {"score", "income"}
    assert set(prepared.categorical_features) == {"city", "active"}
    assert prepared.class_labels == ["approved", "declined"]

    # Feature schema stats must match X_train only (not full df)
    schema_by_name = {spec.name: spec for spec in prepared.feature_schema}
    train_income = pd.to_numeric(prepared.X_train["income"], errors="coerce").dropna()
    assert schema_by_name["income"].min_value == pytest.approx(float(train_income.min()))
    assert schema_by_name["income"].max_value == pytest.approx(float(train_income.max()))


def test_sparse_class_falls_back_to_random_split_and_single_class_fails() -> None:
    df = _make_classification_df(rows=20)
    # Force a class with only 1 sample
    df.loc[0, "decision"] = "rare_class"
    prepared = prepare_train_test_data(
        df=df,
        target_column="decision",
        task_type="classification",
        test_size=0.2,
        random_state=42,
    )
    assert prepared.split_strategy == "random"
    assert any("random split" in w.lower() for w in prepared.warnings)

    # Single class must fail cleanly
    single_class_df = df.copy()
    single_class_df["decision"] = "only_one"
    with pytest.raises(AppError) as exc_info:
        prepare_train_test_data(single_class_df, "decision", "classification")
    assert exc_info.value.error_code == "insufficient_target_classes"


def test_registry_lists_models_and_rejects_unknown_key() -> None:
    cls_models = list_models("classification")
    reg_models = list_models("regression")
    assert len(cls_models) >= 5
    assert len(reg_models) >= 5
    assert get_model_spec("classification", "random_forest").name == "Random Forest Classifier"

    with pytest.raises(AppError) as exc_info:
        get_model_spec("regression", "nonexistent_model")
    assert exc_info.value.error_code == "invalid_model_key"


def test_single_model_classification_and_regression_evaluations() -> None:
    cls_df = _make_classification_df(rows=45)
    cls_eval, _, _ = run_single_model(
        df=cls_df,
        target_column="decision",
        task_type="classification",
        model_key="random_forest",
    )
    assert cls_eval.primary_metric_name == "f1_weighted"
    assert 0.0 <= (cls_eval.metrics["accuracy"] or 0.0) <= 1.0
    assert cls_eval.charts["confusion_matrix"]["labels"] == ["approved", "declined"]
    assert cls_eval.charts["roc_curve"] is not None
    assert cls_eval.charts["feature_importance"] is not None
    # Ensure entire payload is strictly JSON serializable
    json.dumps(cls_eval.model_dump())

    reg_df = _make_regression_df(rows=45)
    reg_eval, _, _ = run_single_model(
        df=reg_df,
        target_column="price",
        task_type="regression",
        model_key="ridge",
    )
    assert reg_eval.primary_metric_name == "r2"
    assert reg_eval.metrics["r2"] is not None
    assert reg_eval.metrics["rmse"] is not None
    assert len(reg_eval.charts["actual_vs_predicted"]["points"]) == reg_eval.test_rows
    assert len(reg_eval.charts["residuals"]["points"]) == reg_eval.test_rows
    assert reg_eval.charts["residual_histogram"] is not None
    json.dumps(reg_eval.model_dump())


def test_all_models_sequential_ranking_and_error_isolation() -> None:
    cls_df = _make_classification_df(rows=45)
    specs = [
        get_model_spec("classification", "logistic_regression"),
        ModelSpec(
            key="broken_model",
            name="Broken Estimator",
            task_type="classification",
            description="Intentional failure test double",
            factory=_BrokenEstimator,
        ),
        get_model_spec("classification", "random_forest"),
    ]

    result, best_pipeline, best_spec, _ = run_all_models(
        df=cls_df,
        target_column="decision",
        task_type="classification",
        model_specs=specs,
    )

    assert best_pipeline is not None
    assert best_spec.key in {"logistic_regression", "random_forest"}
    assert result.best_model_key == best_spec.key

    by_key = {entry.model_key: entry for entry in result.leaderboard}
    assert by_key["broken_model"].status == "failed"
    assert "Simulated solver divergence" in (by_key["broken_model"].error or "")
    assert by_key["broken_model"].rank is None

    success_ranks = [e.rank for e in result.leaderboard if e.status == "success"]
    assert success_ranks == [1, 2]
    assert len(result.comparison_chart["labels"]) == 2
    json.dumps(result.model_dump())


def test_joblib_artifact_save_reload_and_single_row_inference(tmp_path: Path) -> None:
    settings = Settings(
        upload_dir=str(tmp_path / "uploads"),
        artifact_dir=str(tmp_path / "artifacts"),
    )
    artifacts = ArtifactService(settings)

    cls_df = _make_classification_df(rows=45)
    eval_result, pipeline, prepared = run_single_model(
        df=cls_df,
        target_column="decision",
        task_type="classification",
        model_key="logistic_regression",
    )

    saved_meta = artifacts.save_artifact(
        dataset_id="0123456789abcdef",
        target_column="decision",
        task_type="classification",
        model_key=eval_result.model_key,
        model_name=eval_result.model_name,
        mode="single",
        pipeline=pipeline,
        label_encoder=prepared.label_encoder,
        feature_schema=prepared.feature_schema,
        dropped_feature_columns=prepared.dropped_feature_columns,
        class_labels=prepared.class_labels,
        primary_metric_name=eval_result.primary_metric_name,
        primary_score=eval_result.primary_score,
    )

    bundle, loaded_meta = artifacts.load_artifact(saved_meta.model_id)
    assert loaded_meta.model_key == "logistic_regression"
    assert loaded_meta.class_labels == ["approved", "declined"]

    # Valid row + unseen category + missing numeric value handled smoothly
    pred_out = predict_from_bundle(
        bundle,
        {
            "score": None,
            "income": 85000,
            "city": "Chicago_Unseen",
            "active": "True",
        },
    )
    assert pred_out["prediction"] in {"approved", "declined"}
    assert pred_out["probabilities"] is not None
    assert pytest.approx(sum(pred_out["probabilities"].values()), abs=1e-4) == 1.0

    # Invalid text in numeric input raises clean AppError
    with pytest.raises(AppError) as bad_val:
        predict_from_bundle(bundle, {"score": "not-a-number", "income": 50000})
    assert bad_val.value.error_code == "invalid_feature_value"

    # Missing model_id raises 404 AppError
    with pytest.raises(AppError) as not_found:
        artifacts.load_artifact("fedcba9876543210")
    assert not_found.value.error_code == "model_not_found"
