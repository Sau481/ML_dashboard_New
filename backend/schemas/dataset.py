"""Pydantic schemas for dataset upload, profiling, and target analysis."""

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["classification", "regression"]
SemanticType = Literal["numeric", "categorical", "boolean", "datetime"]


class ColumnProfile(BaseModel):
    """Summary profile for a single dataset column."""

    name: str
    dtype: str
    semantic_type: SemanticType
    missing_count: int
    missing_pct: float
    unique_count: int
    sample_values: list[Any] = Field(default_factory=list)
    min_value: float | None = None
    max_value: float | None = None
    mean_value: float | None = None


class TargetAnalysis(BaseModel):
    """Target column diagnostics, task suggestion, and override state."""

    target_column: str
    suggested_task: TaskType
    selected_task: TaskType
    is_overridden: bool = False
    suggestion_reason: str
    warnings: list[str] = Field(default_factory=list)
    missing_count: int
    non_null_count: int
    unique_count: int
    class_counts: dict[str, int] | None = None
    numeric_summary: dict[str, float | None] | None = None
    can_override_to_classification: bool = True
    can_override_to_regression: bool = True
    override_block_reasons: dict[str, str] = Field(default_factory=dict)


class DatasetUploadResponse(BaseModel):
    """Response returned after uploading and profiling a CSV/Excel dataset."""

    dataset_id: str
    filename: str
    row_count: int
    column_count: int
    columns: list[str]
    default_target: str
    profiles: list[ColumnProfile]
    preview_rows: list[dict[str, Any]]
    target_analysis: TargetAnalysis


class TargetAnalyzeRequest(BaseModel):
    """Request payload to analyze a target column or apply a manual task override."""

    target_column: str | None = None
    task_type_override: TaskType | None = None
