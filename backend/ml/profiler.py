"""Dataset column profiling and target task-type analysis."""

import math
from typing import Any

from fastapi import status
import numpy as np
import pandas as pd

from backend.core.errors import AppError
from backend.ml.data_loader import sanitize_value
from backend.schemas.dataset import (
    ColumnProfile,
    SemanticType,
    TargetAnalysis,
    TaskType,
)

LOW_CARDINALITY_NUMERIC_THRESHOLD = 15
HIGH_CARDINALITY_CLASS_WARNING = 20
MAX_CLASSIFICATION_UNIQUE_CLASSES = 100
MAX_CLASS_COUNTS_RETURNED = 30


def infer_semantic_type(series: pd.Series) -> SemanticType:
    """Infer a high-level semantic column type from a pandas Series."""
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    non_null = series.dropna()
    if not non_null.empty and all(isinstance(val, (bool, np.bool_)) for val in non_null.head(50)):
        return "boolean"
    return "categorical"


def profile_dataframe(df: pd.DataFrame) -> list[ColumnProfile]:
    """Generate per-column summary profiles with JSON-safe statistics."""
    total_rows = len(df)
    profiles: list[ColumnProfile] = []

    for col in df.columns:
        series = df[col]
        semantic_type = infer_semantic_type(series)
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0
        non_null = series.dropna()
        unique_count = int(non_null.nunique(dropna=True))

        sample_values = [sanitize_value(v) for v in non_null.unique()[:5]]

        min_val: float | None = None
        max_val: float | None = None
        mean_val: float | None = None
        if semantic_type == "numeric" and not non_null.empty:
            numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
            finite_vals = numeric_vals[np.isfinite(numeric_vals)]
            if not finite_vals.empty:
                min_val = sanitize_value(finite_vals.min())
                max_val = sanitize_value(finite_vals.max())
                mean_val = sanitize_value(round(float(finite_vals.mean()), 6))

        profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=str(series.dtype),
                semantic_type=semantic_type,
                missing_count=missing_count,
                missing_pct=missing_pct,
                unique_count=unique_count,
                sample_values=sample_values,
                min_value=min_val,
                max_value=max_val,
                mean_value=mean_val,
            )
        )

    return profiles


def _is_integer_valued(numeric_series: pd.Series) -> bool:
    """Return True if all finite values in a numeric series represent whole integers."""
    if numeric_series.empty:
        return False
    values = numeric_series.to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    return bool(np.all(np.floor(finite) == finite))


def analyze_target(
    df: pd.DataFrame,
    target_column: str,
    task_type_override: TaskType | None = None,
) -> TargetAnalysis:
    """Profile the selected target column, suggest a task type, and validate overrides."""
    if target_column not in df.columns:
        raise AppError(
            message=f"Target column '{target_column}' was not found in the dataset.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_target_column",
            details={"target_column": target_column, "available_columns": list(df.columns)},
        )

    series = df[target_column]
    semantic_type = infer_semantic_type(series)
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    non_null_count = int(len(non_null))
    unique_count = int(non_null.nunique(dropna=True))

    warnings: list[str] = []
    override_block_reasons: dict[str, str] = {}
    can_override_to_classification = True
    can_override_to_regression = True

    if missing_count > 0:
        warnings.append(
            f"Target column has {missing_count} missing value(s); rows with missing targets will be dropped before training."
        )

    if non_null_count == 0:
        warnings.append("Target column contains no non-null values.")
        can_override_to_classification = False
        can_override_to_regression = False
        override_block_reasons["classification"] = "Target has no non-null values."
        override_block_reasons["regression"] = "Target has no non-null values."
        suggested_task: TaskType = "classification"
        suggestion_reason = "Defaulted to classification because target has no valid values."
    elif semantic_type in {"categorical", "boolean", "datetime"}:
        suggested_task = "classification"
        can_override_to_regression = False
        override_block_reasons["regression"] = (
            f"Regression requires a numeric target column (detected '{semantic_type}')."
        )
        if semantic_type == "datetime":
            suggestion_reason = "Datetime target detected; suggested classification."
            warnings.append("Datetime columns are generally unsuitable as direct prediction targets.")
        elif semantic_type == "boolean":
            suggestion_reason = "Boolean target detected; suggested binary classification."
        else:
            suggestion_reason = f"Categorical target with {unique_count} distinct value(s); suggested classification."
    else:
        # Numeric target column
        numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
        finite_vals = numeric_vals[np.isfinite(numeric_vals)]
        is_int_like = _is_integer_valued(finite_vals)
        unique_ratio = unique_count / non_null_count if non_null_count > 0 else 0.0

        if (
            unique_count <= LOW_CARDINALITY_NUMERIC_THRESHOLD
            and is_int_like
            and unique_count < non_null_count
            and unique_ratio <= 0.5
        ):
            suggested_task = "classification"
            suggestion_reason = (
                f"Numeric integer-like target has only {unique_count} distinct value(s); suggested classification."
            )
            if unique_count >= 2:
                warnings.append(
                    f"Ambiguous low-cardinality numeric target ({unique_count} unique integer values). "
                    "Use the manual override if you want regression instead."
                )
        else:
            suggested_task = "regression"
            suggestion_reason = (
                f"Continuous/high-cardinality numeric target ({unique_count} unique value(s)); suggested regression."
            )

        if unique_count > MAX_CLASSIFICATION_UNIQUE_CLASSES and unique_ratio > 0.5:
            can_override_to_classification = False
            override_block_reasons["classification"] = (
                f"Target has {unique_count} unique numeric values (too many distinct classes for classification)."
            )

    if non_null_count > 0 and unique_count < 2:
        warnings.append(
            "Target column has only 1 unique value; model training requires at least 2 distinct values."
        )

    if (
        suggested_task == "classification"
        and non_null_count >= 20
        and unique_count > HIGH_CARDINALITY_CLASS_WARNING
    ):
        unique_ratio = unique_count / non_null_count
        if unique_ratio > 0.8:
            warnings.append(
                f"Target appears ID-like or very high-cardinality ({unique_count} unique values across {non_null_count} rows)."
            )
        else:
            warnings.append(
                f"Target has {unique_count} distinct classes; classification performance may degrade with sparse classes."
            )

    selected_task: TaskType = suggested_task
    is_overridden = False
    if task_type_override is not None:
        if task_type_override == "regression" and not can_override_to_regression:
            raise AppError(
                message=override_block_reasons.get(
                    "regression", "Cannot override target task type to regression."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="invalid_task_override",
                details={"target_column": target_column, "requested_task": task_type_override},
            )
        if task_type_override == "classification" and not can_override_to_classification:
            raise AppError(
                message=override_block_reasons.get(
                    "classification", "Cannot override target task type to classification."
                ),
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="invalid_task_override",
                details={"target_column": target_column, "requested_task": task_type_override},
            )
        selected_task = task_type_override
        is_overridden = task_type_override != suggested_task

    class_counts: dict[str, int] | None = None
    numeric_summary: dict[str, float | None] | None = None

    if selected_task == "classification" and non_null_count > 0:
        counts = non_null.astype(str).value_counts().head(MAX_CLASS_COUNTS_RETURNED)
        class_counts = {str(label): int(cnt) for label, cnt in counts.items()}

    if semantic_type == "numeric" and non_null_count > 0:
        numeric_vals = pd.to_numeric(non_null, errors="coerce").dropna()
        finite_vals = numeric_vals[np.isfinite(numeric_vals)]
        if not finite_vals.empty:
            std_val = float(finite_vals.std(ddof=1)) if len(finite_vals) > 1 else 0.0
            numeric_summary = {
                "min": sanitize_value(finite_vals.min()),
                "max": sanitize_value(finite_vals.max()),
                "mean": sanitize_value(round(float(finite_vals.mean()), 6)),
                "median": sanitize_value(round(float(finite_vals.median()), 6)),
                "std": sanitize_value(round(std_val, 6)) if math.isfinite(std_val) else None,
            }

    return TargetAnalysis(
        target_column=target_column,
        suggested_task=suggested_task,
        selected_task=selected_task,
        is_overridden=is_overridden,
        suggestion_reason=suggestion_reason,
        warnings=warnings,
        missing_count=missing_count,
        non_null_count=non_null_count,
        unique_count=unique_count,
        class_counts=class_counts,
        numeric_summary=numeric_summary,
        can_override_to_classification=can_override_to_classification,
        can_override_to_regression=can_override_to_regression,
        override_block_reasons=override_block_reasons,
    )
