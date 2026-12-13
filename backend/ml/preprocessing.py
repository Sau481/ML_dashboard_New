"""Leakage-free train/test splitting, feature filtering, and Scikit-learn ColumnTransformer builder."""

from dataclasses import dataclass
from typing import Any, Literal

from fastapi import status
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from backend.core.errors import AppError
from backend.ml.data_loader import sanitize_value
from backend.ml.profiler import infer_semantic_type
from backend.schemas.dataset import TaskType
from backend.schemas.training import FeatureSpec, SplitStrategy

MIN_USABLE_ROWS = 4
HIGH_CARDINALITY_MIN_UNIQUE = 50
HIGH_CARDINALITY_RATIO = 0.8
MAX_SCHEMA_CATEGORIES = 50
MAX_ONEHOT_CATEGORIES = 50


@dataclass
class PreparedSplit:
    """Result of splitting and analyzing training features without test leakage."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    label_encoder: LabelEncoder | None
    class_labels: list[str] | None
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_feature_columns: list[str]
    dropped_target_rows: int
    split_strategy: SplitStrategy
    warnings: list[str]
    feature_schema: list[FeatureSpec]


def _prepare_feature_frame(
    df: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> pd.DataFrame:
    """Coerce numeric infinities to NaN and categorical/boolean columns to object strings."""
    out = df.copy()
    for col in numeric_cols:
        series = pd.to_numeric(out[col], errors="coerce").astype(float)
        out[col] = series.replace([np.inf, -np.inf], np.nan)
    for col in categorical_cols:
        series = out[col]
        mask = series.isna()
        converted = series.astype(str)
        converted[mask] = np.nan
        out[col] = converted.astype(object)
    return out


def _extract_feature_schema(
    X_train: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> list[FeatureSpec]:
    """Build input feature schema strictly from training split statistics."""
    specs: list[FeatureSpec] = []
    for col in X_train.columns:
        if col in numeric_features:
            series = pd.to_numeric(X_train[col], errors="coerce").dropna()
            finite = series[np.isfinite(series)]
            min_val = sanitize_value(finite.min()) if not finite.empty else None
            max_val = sanitize_value(finite.max()) if not finite.empty else None
            med_val = sanitize_value(round(float(finite.median()), 6)) if not finite.empty else None
            specs.append(
                FeatureSpec(
                    name=str(col),
                    kind="numeric",
                    nullable=True,
                    default_value=med_val,
                    min_value=min_val,
                    max_value=max_val,
                    median_value=med_val,
                )
            )
        elif col in categorical_features:
            non_null = X_train[col].dropna().astype(str)
            counts = non_null.value_counts()
            categories = sorted(counts.index[:MAX_SCHEMA_CATEGORIES].tolist())
            default_cat = str(counts.index[0]) if not counts.empty else None
            specs.append(
                FeatureSpec(
                    name=str(col),
                    kind="categorical",
                    nullable=True,
                    default_value=default_cat,
                    categories=categories,
                )
            )
    return specs


def prepare_train_test_data(
    df: pd.DataFrame,
    target_column: str,
    task_type: TaskType,
    test_size: float = 0.2,
    random_state: int = 42,
) -> PreparedSplit:
    """Clean target, perform train/test split first, and filter features strictly on train."""
    if target_column not in df.columns:
        raise AppError(
            message=f"Target column '{target_column}' was not found in the dataset.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_target_column",
        )

    if not (0.05 <= test_size <= 0.5):
        raise AppError(
            message="test_size must be between 0.05 and 0.50.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="invalid_test_size",
        )

    warnings: list[str] = []
    initial_rows = len(df)
    clean_df = df.dropna(subset=[target_column]).reset_index(drop=True)
    dropped_target_rows = initial_rows - len(clean_df)
    if dropped_target_rows > 0:
        warnings.append(f"Dropped {dropped_target_rows} row(s) with missing target values.")

    if len(clean_df) < MIN_USABLE_ROWS:
        raise AppError(
            message=f"Need at least {MIN_USABLE_ROWS} valid rows after dropping missing targets (got {len(clean_df)}).",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="insufficient_rows_for_training",
        )

    X_all = clean_df.drop(columns=[target_column])
    if X_all.shape[1] == 0:
        raise AppError(
            message="Dataset must contain at least one feature column besides the target.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="no_feature_columns",
        )

    raw_y = clean_df[target_column]
    label_encoder: LabelEncoder | None = None
    class_labels: list[str] | None = None

    if task_type == "classification":
        y_str = raw_y.astype(str)
        if y_str.nunique() < 2:
            raise AppError(
                message="Classification requires at least 2 distinct target classes.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="insufficient_target_classes",
            )
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y_str.to_numpy())
        class_labels = [str(cls_name) for cls_name in label_encoder.classes_]
    else:
        numeric_y = pd.to_numeric(raw_y, errors="coerce")
        valid_mask = numeric_y.notna() & np.isfinite(numeric_y)
        non_numeric_dropped = int((~valid_mask).sum())
        if non_numeric_dropped > 0:
            clean_df = clean_df.loc[valid_mask].reset_index(drop=True)
            X_all = clean_df.drop(columns=[target_column])
            numeric_y = numeric_y.loc[valid_mask].reset_index(drop=True)
            dropped_target_rows += non_numeric_dropped
            warnings.append(f"Dropped {non_numeric_dropped} non-numeric/non-finite target row(s).")

        if len(numeric_y) < MIN_USABLE_ROWS:
            raise AppError(
                message="Regression requires at least 4 valid numeric target rows.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="non_numeric_target",
            )
        y_encoded = numeric_y.to_numpy(dtype=float)

    # Split BEFORE any feature statistics, imputation, scaling, or encoding
    split_strategy: SplitStrategy = "random"
    if task_type == "classification":
        _, counts = np.unique(y_encoded, return_counts=True)
        n_classes = len(counts)
        test_count = max(1, int(round(len(y_encoded) * test_size)))
        train_count = len(y_encoded) - test_count
        can_stratify = (
            int(counts.min()) >= 2
            and test_count >= n_classes
            and train_count >= n_classes
        )
        if can_stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all,
                y_encoded,
                test_size=test_size,
                random_state=random_state,
                stratify=y_encoded,
            )
            split_strategy = "stratified"
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X_all,
                y_encoded,
                test_size=test_size,
                random_state=random_state,
            )
            warnings.append(
                "Used random split instead of stratified split due to sparse class counts."
            )

        if len(np.unique(y_train)) < 2:
            raise AppError(
                message="Training split contains fewer than 2 target classes.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="insufficient_train_classes",
            )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_all,
            y_encoded,
            test_size=test_size,
            random_state=random_state,
        )

    # Inspect and filter features strictly using X_train to prevent test leakage
    dropped_feature_columns: list[str] = []
    numeric_features: list[str] = []
    categorical_features: list[str] = []
    n_train = len(X_train)

    for col in X_train.columns:
        col_name = str(col)
        series = X_train[col]
        non_null = series.dropna()

        if non_null.empty:
            dropped_feature_columns.append(col_name)
            warnings.append(f"Dropped '{col_name}' (all values missing in training split).")
            continue

        unique_count = int(non_null.nunique(dropna=True))
        if unique_count <= 1:
            dropped_feature_columns.append(col_name)
            warnings.append(f"Dropped constant feature '{col_name}'.")
            continue

        semantic_type = infer_semantic_type(series)
        if semantic_type == "datetime":
            dropped_feature_columns.append(col_name)
            warnings.append(f"Dropped datetime feature '{col_name}'.")
            continue

        if semantic_type == "numeric":
            numeric_features.append(col_name)
        else:
            unique_ratio = unique_count / len(non_null)
            is_id_like = (
                semantic_type == "categorical"
                and (
                    (unique_count >= HIGH_CARDINALITY_MIN_UNIQUE and unique_ratio >= HIGH_CARDINALITY_RATIO)
                    or (n_train >= 15 and unique_count == len(non_null) and (
                        col_name.lower() in {"id", "uuid", "index"}
                        or col_name.lower().endswith("_id")
                    ))
                )
            )
            if is_id_like:
                dropped_feature_columns.append(col_name)
                warnings.append(
                    f"Dropped high-cardinality/ID-like column '{col_name}' ({unique_count} unique values)."
                )
                continue
            categorical_features.append(col_name)

    kept_columns = [c for c in X_train.columns if str(c) not in set(dropped_feature_columns)]
    if not kept_columns:
        raise AppError(
            message="No usable feature columns remain after dropping constant, empty, or ID-like columns.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="no_usable_features",
            details={"dropped_feature_columns": dropped_feature_columns},
        )

    X_train_clean = _prepare_feature_frame(
        X_train[kept_columns], numeric_features, categorical_features
    )
    X_test_clean = _prepare_feature_frame(
        X_test[kept_columns], numeric_features, categorical_features
    )

    feature_schema = _extract_feature_schema(
        X_train=X_train_clean,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    return PreparedSplit(
        X_train=X_train_clean,
        X_test=X_test_clean,
        y_train=y_train,
        y_test=y_test,
        label_encoder=label_encoder,
        class_labels=class_labels,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        dropped_feature_columns=dropped_feature_columns,
        dropped_target_rows=dropped_target_rows,
        split_strategy=split_strategy,
        warnings=warnings,
        feature_schema=feature_schema,
    )


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
) -> ColumnTransformer:
    """Construct a Scikit-learn ColumnTransformer for mixed numeric/categorical tabular data."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="infrequent_if_exist",
                        max_categories=MAX_ONEHOT_CATEGORIES,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("cat", categorical_pipeline, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")
