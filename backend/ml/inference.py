"""Single-row inference validation and prediction execution against persisted Joblib bundles."""

import math
from typing import Any

from fastapi import status
import numpy as np
import pandas as pd

from backend.core.errors import AppError
from backend.ml.data_loader import sanitize_value


def predict_from_bundle(bundle: dict[str, Any], raw_features: dict[str, Any]) -> dict[str, Any]:
    """Validate/coerce a single input row against feature_schema and run pipeline inference."""
    pipeline = bundle["pipeline"]
    label_encoder = bundle.get("label_encoder")
    task_type = bundle["task_type"]
    feature_schema: list[dict[str, Any]] = bundle["feature_schema"]

    row_data: dict[str, Any] = {}
    for spec in feature_schema:
        name = spec["name"]
        kind = spec["kind"]
        raw_val = raw_features.get(name)

        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            row_data[name] = np.nan
            continue

        if kind == "numeric":
            if isinstance(raw_val, bool):
                raise AppError(
                    message=f"Feature '{name}' expects a numeric value (got boolean).",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="invalid_feature_value",
                    details={"feature": name, "expected": "numeric", "received": raw_val},
                )
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise AppError(
                    message=f"Feature '{name}' expects a numeric value (got '{raw_val}').",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="invalid_feature_value",
                    details={"feature": name, "expected": "numeric", "received": raw_val},
                ) from exc
            if not math.isfinite(num_val):
                raise AppError(
                    message=f"Feature '{name}' must be a finite number.",
                    status_code=status.HTTP_400_BAD_REQUEST,
                    error_code="invalid_feature_value",
                    details={"feature": name, "expected": "finite numeric"},
                )
            row_data[name] = num_val
        else:
            row_data[name] = str(raw_val)

    input_df = pd.DataFrame([row_data], columns=[spec["name"] for spec in feature_schema])
    raw_pred = pipeline.predict(input_df)[0]

    probabilities: dict[str, float] | None = None
    if task_type == "classification":
        if label_encoder is not None:
            decoded = label_encoder.inverse_transform([int(raw_pred)])[0]
            prediction: Any = sanitize_value(decoded)
            class_labels = [str(c) for c in label_encoder.classes_]
        else:
            prediction = sanitize_value(raw_pred)
            class_labels = bundle.get("class_labels") or []

        if hasattr(pipeline, "predict_proba"):
            try:
                probs = pipeline.predict_proba(input_df)[0]
                if len(class_labels) == len(probs):
                    probabilities = {
                        label: round(float(prob), 6)
                        for label, prob in sorted(
                            zip(class_labels, probs),
                            key=lambda item: item[1],
                            reverse=True,
                        )
                    }
            except Exception:
                probabilities = None
    else:
        prediction = sanitize_value(round(float(raw_pred), 6))

    return {
        "prediction": prediction,
        "task_type": task_type,
        "target_column": bundle["target_column"],
        "probabilities": probabilities,
    }
