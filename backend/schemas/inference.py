"""Pydantic schemas for custom single-row inference requests and responses."""

from typing import Any

from pydantic import BaseModel, Field, field_validator

from backend.schemas.dataset import TaskType


class PredictRequest(BaseModel):
    """Request payload for running custom single-row inference."""

    model_id: str = Field(..., min_length=1)
    features: dict[str, Any]

    @field_validator("features")
    @classmethod
    def validate_non_empty_features(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Reject empty feature dictionaries with no input values."""
        if not value:
            raise ValueError("features must contain at least one feature entry.")
        return value


class PredictResponse(BaseModel):
    """Response returned after executing single-row inference on a persisted pipeline."""

    model_id: str
    model_key: str
    model_name: str
    task_type: TaskType
    target_column: str
    prediction: Any
    probabilities: dict[str, float] | None = None
