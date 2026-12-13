"""Evaluation engine for Single Model detailed diagnostics and All Models summary metrics."""

import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from backend.schemas.dataset import TaskType

MAX_SCATTER_POINTS = 300
MAX_ROC_POINTS = 100
MAX_FEATURE_IMPORTANCES = 15


def _safe_float(value: Any, decimals: int = 6) -> float | None:
    """Convert numeric metrics to finite rounded floats, returning None for NaN/Inf."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, decimals)


def _clean_feature_name(raw_name: str) -> str:
    """Strip ColumnTransformer prefix (num__/cat__) for readable labels."""
    if "__" in raw_name:
        return raw_name.split("__", 1)[1]
    return raw_name


def extract_feature_importances(
    pipeline: Pipeline,
    top_n: int = MAX_FEATURE_IMPORTANCES,
) -> dict[str, Any] | None:
    """Extract top feature importances or absolute coefficients when exposed by estimator."""
    preprocessor = pipeline.named_steps.get("preprocessor")
    estimator = pipeline.named_steps.get("estimator")
    if preprocessor is None or estimator is None:
        return None

    raw_importances: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        raw_importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        raw_importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_importances is None or raw_importances.size == 0:
        return None

    try:
        feature_names = [_clean_feature_name(str(n)) for n in preprocessor.get_feature_names_out()]
    except Exception:
        feature_names = [f"feature_{i}" for i in range(raw_importances.size)]

    if len(feature_names) != raw_importances.size:
        return None

    pairs = []
    for name, score in zip(feature_names, raw_importances):
        cleaned = _safe_float(score)
        if cleaned is not None:
            pairs.append((name, cleaned))

    if not pairs:
        return None

    pairs.sort(key=lambda item: item[1], reverse=True)
    top_pairs = pairs[:top_n]
    return {
        "features": [p[0] for p in top_pairs],
        "importances": [p[1] for p in top_pairs],
    }


def _downsample_indices(length: int, max_points: int) -> np.ndarray:
    """Return deterministic evenly spaced indices capped at `max_points`."""
    if length <= max_points:
        return np.arange(length)
    return np.linspace(0, length - 1, num=max_points, dtype=int)


def _compute_classification_scores(
    pipeline: Pipeline,
    X_test: Any,
    y_test: np.ndarray,
    n_classes: int,
) -> tuple[float | None, dict[str, Any] | None]:
    """Compute ROC-AUC and binary ROC curve points when supported and well-defined."""
    estimator = pipeline.named_steps.get("estimator")
    y_score: np.ndarray | None = None

    if hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(X_test)
            if probs.ndim == 2 and probs.shape[1] >= 2:
                y_score = probs[:, 1] if n_classes == 2 else probs
        except Exception:
            y_score = None
    elif hasattr(estimator, "decision_function") and hasattr(pipeline, "decision_function"):
        try:
            y_score = pipeline.decision_function(X_test)
        except Exception:
            y_score = None

    if y_score is None:
        return None, None

    roc_auc: float | None = None
    roc_payload: dict[str, Any] | None = None

    try:
        if n_classes == 2 and len(np.unique(y_test)) == 2:
            score_1d = y_score[:, 1] if y_score.ndim == 2 else y_score
            roc_auc = _safe_float(roc_auc_score(y_test, score_1d))
            fpr, tpr, _ = roc_curve(y_test, score_1d)
            idx = _downsample_indices(len(fpr), MAX_ROC_POINTS)
            roc_payload = {
                "fpr": [_safe_float(v, 4) for v in fpr[idx]],
                "tpr": [_safe_float(v, 4) for v in tpr[idx]],
                "auc": roc_auc,
            }
        elif n_classes > 2 and y_score.ndim == 2 and y_score.shape[1] == n_classes:
            if len(np.unique(y_test)) == n_classes:
                roc_auc = _safe_float(
                    roc_auc_score(y_test, y_score, multi_class="ovr", average="weighted")
                )
    except ValueError:
        roc_auc = None
        roc_payload = None

    return roc_auc, roc_payload


def evaluate_single_model(
    pipeline: Pipeline,
    X_test: Any,
    y_test: np.ndarray,
    task_type: TaskType,
    class_labels: list[str] | None = None,
) -> tuple[str, float | None, dict[str, float | None], dict[str, Any]]:
    """Compute detailed metrics and Chart.js-ready chart payloads for a trained pipeline."""
    y_pred = pipeline.predict(X_test)
    feature_importance = extract_feature_importances(pipeline)

    if task_type == "classification":
        labels = class_labels or [str(c) for c in np.unique(y_test)]
        label_indices = list(range(len(labels)))

        accuracy = _safe_float(accuracy_score(y_test, y_pred))
        precision_w = _safe_float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
        recall_w = _safe_float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
        f1_w = _safe_float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        precision_m = _safe_float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        recall_m = _safe_float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_m = _safe_float(f1_score(y_test, y_pred, average="macro", zero_division=0))

        roc_auc, roc_payload = _compute_classification_scores(
            pipeline=pipeline,
            X_test=X_test,
            y_test=y_test,
            n_classes=len(labels),
        )

        cm = confusion_matrix(y_test, y_pred, labels=label_indices)
        p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
            y_test, y_pred, labels=label_indices, zero_division=0
        )

        metrics: dict[str, float | None] = {
            "accuracy": accuracy,
            "precision_weighted": precision_w,
            "recall_weighted": recall_w,
            "f1_weighted": f1_w,
            "precision_macro": precision_m,
            "recall_macro": recall_m,
            "f1_macro": f1_m,
            "roc_auc": roc_auc,
        }
        charts: dict[str, Any] = {
            "confusion_matrix": {
                "labels": labels,
                "matrix": [[int(cell) for cell in row] for row in cm],
            },
            "class_metrics": {
                "labels": labels,
                "precision": [_safe_float(v, 4) for v in p_cls],
                "recall": [_safe_float(v, 4) for v in r_cls],
                "f1": [_safe_float(v, 4) for v in f1_cls],
                "support": [int(v) for v in sup_cls],
            },
            "roc_curve": roc_payload,
            "feature_importance": feature_importance,
        }
        return "f1_weighted", f1_w, metrics, charts

    # Regression detailed evaluation
    y_true_f = np.asarray(y_test, dtype=float)
    y_pred_f = np.asarray(y_pred, dtype=float)

    r2 = _safe_float(r2_score(y_true_f, y_pred_f))
    mae = _safe_float(mean_absolute_error(y_true_f, y_pred_f))
    mse = _safe_float(mean_squared_error(y_true_f, y_pred_f))
    rmse = _safe_float(math.sqrt(mse)) if mse is not None and mse >= 0 else None

    non_zero_mask = np.abs(y_true_f) > 1e-12
    mape: float | None = None
    if np.any(non_zero_mask):
        raw_mape = np.mean(np.abs((y_true_f[non_zero_mask] - y_pred_f[non_zero_mask]) / y_true_f[non_zero_mask])) * 100.0
        mape = _safe_float(raw_mape, 4)

    residuals_arr = y_true_f - y_pred_f
    idx = _downsample_indices(len(y_true_f), MAX_SCATTER_POINTS)
    actual_vs_pred_points = [
        {"x": _safe_float(y_true_f[i], 4), "y": _safe_float(y_pred_f[i], 4)}
        for i in idx
        if _safe_float(y_true_f[i], 4) is not None and _safe_float(y_pred_f[i], 4) is not None
    ]
    residual_points = [
        {"x": _safe_float(y_pred_f[i], 4), "y": _safe_float(residuals_arr[i], 4)}
        for i in idx
        if _safe_float(y_pred_f[i], 4) is not None and _safe_float(residuals_arr[i], 4) is not None
    ]

    finite_residuals = residuals_arr[np.isfinite(residuals_arr)]
    hist_payload: dict[str, Any] | None = None
    if finite_residuals.size > 0:
        bin_count = min(10, max(3, int(math.sqrt(finite_residuals.size))))
        counts, bin_edges = np.histogram(finite_residuals, bins=bin_count)
        bin_labels = [
            f"{bin_edges[i]:.2f} to {bin_edges[i + 1]:.2f}"
            for i in range(len(counts))
        ]
        hist_payload = {
            "labels": bin_labels,
            "counts": [int(c) for c in counts],
        }

    metrics = {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
        "mse": mse,
        "mape": mape,
    }
    charts = {
        "actual_vs_predicted": {"points": actual_vs_pred_points},
        "residuals": {"points": residual_points},
        "residual_histogram": hist_payload,
        "feature_importance": feature_importance,
    }
    return "r2", r2, metrics, charts


def evaluate_summary_metrics(
    pipeline: Pipeline,
    X_test: Any,
    y_test: np.ndarray,
    task_type: TaskType,
) -> tuple[str, float | None, dict[str, float | None]]:
    """Compute concise summary metrics for All Models leaderboard comparison."""
    y_pred = pipeline.predict(X_test)

    if task_type == "classification":
        f1_w = _safe_float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        summary = {
            "accuracy": _safe_float(accuracy_score(y_test, y_pred)),
            "f1_weighted": f1_w,
            "precision_weighted": _safe_float(
                precision_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
            "recall_weighted": _safe_float(
                recall_score(y_test, y_pred, average="weighted", zero_division=0)
            ),
        }
        return "f1_weighted", f1_w, summary

    y_true_f = np.asarray(y_test, dtype=float)
    y_pred_f = np.asarray(y_pred, dtype=float)
    r2 = _safe_float(r2_score(y_true_f, y_pred_f))
    mse = _safe_float(mean_squared_error(y_true_f, y_pred_f))
    rmse = _safe_float(math.sqrt(mse)) if mse is not None and mse >= 0 else None
    mae = _safe_float(mean_absolute_error(y_true_f, y_pred_f))
    summary = {
        "r2": r2,
        "rmse": rmse,
        "mae": mae,
    }
    return "r2", r2, summary
