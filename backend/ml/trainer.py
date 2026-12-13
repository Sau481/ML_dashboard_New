"""Core orchestration for Single Model training and All Models sequential comparison."""

import math
import time
from typing import Sequence

from fastapi import status
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.core.errors import AppError
from backend.ml.evaluator import evaluate_single_model, evaluate_summary_metrics
from backend.ml.preprocessing import (
    PreparedSplit,
    build_preprocessor,
    prepare_train_test_data,
)
from backend.ml.registry import (
    ModelSpec,
    build_model_pipeline,
    get_model_spec,
    get_models_for_task,
)
from backend.schemas.dataset import TaskType
from backend.schemas.training import (
    AllModelsComparisonResult,
    LeaderboardEntry,
    SingleModelEvaluation,
)


def run_single_model(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    model_key: str,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[SingleModelEvaluation, Pipeline, PreparedSplit]:
    """Prepare leakage-free split, train one model pipeline, and compute detailed diagnostics."""
    spec = get_model_spec(task_type, model_key)
    prepared = prepare_train_test_data(
        df=df,
        target_column=target_column,
        task_type=task_type,
        test_size=test_size,
        random_state=random_state,
    )

    preprocessor = build_preprocessor(
        numeric_features=prepared.numeric_features,
        categorical_features=prepared.categorical_features,
    )
    pipeline = build_model_pipeline(preprocessor, spec.factory())

    start = time.perf_counter()
    try:
        pipeline.fit(prepared.X_train, prepared.y_train)
    except Exception as exc:
        raise AppError(
            message=f"Model '{spec.name}' failed during training: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="model_training_failed",
            details={"model_key": spec.key, "error": str(exc)},
        ) from exc
    elapsed_sec = time.perf_counter() - start
    duration_ms = round(elapsed_sec * 1000.0, 2)
    training_time_sec = round(elapsed_sec, 4)

    primary_name, primary_score, metrics, charts = evaluate_single_model(
        pipeline=pipeline,
        X_test=prepared.X_test,
        y_test=prepared.y_test,
        task_type=task_type,
        class_labels=prepared.class_labels,
    )

    evaluation = SingleModelEvaluation(
        model_key=spec.key,
        model_name=spec.name,
        task_type=task_type,
        train_rows=len(prepared.X_train),
        test_rows=len(prepared.X_test),
        dropped_target_rows=prepared.dropped_target_rows,
        dropped_feature_columns=prepared.dropped_feature_columns,
        split_strategy=prepared.split_strategy,
        warnings=prepared.warnings,
        train_duration_ms=duration_ms,
        training_time_sec=training_time_sec,
        primary_metric_name=primary_name,
        primary_score=primary_score,
        metrics=metrics,
        charts=charts,
    )
    return evaluation, pipeline, prepared


def run_all_models(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    test_size: float = 0.2,
    random_state: int = 42,
    model_specs: Sequence[ModelSpec] | None = None,
) -> tuple[AllModelsComparisonResult, Pipeline, ModelSpec, PreparedSplit]:
    """Train all registered models sequentially on a shared split, rank them, and pick the best."""
    prepared = prepare_train_test_data(
        df=df,
        target_column=target_column,
        task_type=task_type,
        test_size=test_size,
        random_state=random_state,
    )

    specs = list(model_specs) if model_specs is not None else get_models_for_task(task_type)
    primary_metric_name = "f1_weighted" if task_type == "classification" else "r2"

    successful: list[tuple[LeaderboardEntry, Pipeline, ModelSpec]] = []
    failed: list[LeaderboardEntry] = []
    batch_start = time.perf_counter()

    for spec in specs:
        preprocessor = build_preprocessor(
            numeric_features=prepared.numeric_features,
            categorical_features=prepared.categorical_features,
        )
        pipeline = build_model_pipeline(preprocessor, spec.factory())
        start = time.perf_counter()
        try:
            pipeline.fit(prepared.X_train, prepared.y_train)
            metric_name, score, summary_metrics = evaluate_summary_metrics(
                pipeline=pipeline,
                X_test=prepared.X_test,
                y_test=prepared.y_test,
                task_type=task_type,
            )
            elapsed_sec = time.perf_counter() - start
            duration_ms = round(elapsed_sec * 1000.0, 2)
            entry = LeaderboardEntry(
                rank=None,
                model_key=spec.key,
                model_name=spec.name,
                status="success",
                primary_metric_name=metric_name,
                primary_score=score,
                summary_metrics=summary_metrics,
                train_duration_ms=duration_ms,
                training_time_sec=round(elapsed_sec, 4),
            )
            successful.append((entry, pipeline, spec))
        except Exception as exc:
            elapsed_sec = time.perf_counter() - start
            duration_ms = round(elapsed_sec * 1000.0, 2)
            failed.append(
                LeaderboardEntry(
                    rank=None,
                    model_key=spec.key,
                    model_name=spec.name,
                    status="failed",
                    primary_metric_name=primary_metric_name,
                    primary_score=None,
                    summary_metrics={},
                    train_duration_ms=duration_ms,
                    training_time_sec=round(elapsed_sec, 4),
                    error=str(exc),
                )
            )

    if not successful:
        raise AppError(
            message="All candidate models failed to train on this dataset.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="all_models_failed",
            details={"errors": [{"model_key": f.model_key, "error": f.error} for f in failed]},
        )

    def _sort_key(item: tuple[LeaderboardEntry, Pipeline, ModelSpec]) -> tuple[float, float]:
        score = item[0].primary_score
        primary_val = score if score is not None and math.isfinite(score) else float("-inf")
        return (primary_val, -item[0].train_duration_ms)

    successful.sort(key=_sort_key, reverse=True)

    ranked_entries: list[LeaderboardEntry] = []
    for idx, (entry, _, _) in enumerate(successful, start=1):
        ranked_entries.append(entry.model_copy(update={"rank": idx}))

    best_entry = ranked_entries[0]
    best_pipeline = successful[0][1]
    best_spec = successful[0][2]

    secondary_metric_name = "accuracy" if task_type == "classification" else "rmse"
    comparison_chart = {
        "labels": [e.model_name for e in ranked_entries],
        "model_keys": [e.model_key for e in ranked_entries],
        "primary_metric_name": primary_metric_name,
        "primary_scores": [e.primary_score for e in ranked_entries],
        "secondary_metric_name": secondary_metric_name,
        "secondary_scores": [e.summary_metrics.get(secondary_metric_name) for e in ranked_entries],
        "train_durations_ms": [e.train_duration_ms for e in ranked_entries],
    }

    leaderboard = ranked_entries + failed
    result = AllModelsComparisonResult(
        task_type=task_type,
        primary_metric_name=primary_metric_name,
        train_rows=len(prepared.X_train),
        test_rows=len(prepared.X_test),
        dropped_target_rows=prepared.dropped_target_rows,
        dropped_feature_columns=prepared.dropped_feature_columns,
        split_strategy=prepared.split_strategy,
        warnings=prepared.warnings,
        best_model_key=best_spec.key,
        best_model_name=best_spec.name,
        best_model_score=best_entry.primary_score,
        total_training_time_sec=round(time.perf_counter() - batch_start, 4),
        leaderboard=leaderboard,
        comparison_chart=comparison_chart,
    )
    return result, best_pipeline, best_spec, prepared
