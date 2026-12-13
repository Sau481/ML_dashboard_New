"""Pydantic schemas for preprocessing, model registry, evaluation, and artifacts."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.schemas.dataset import TaskType

TrainingMode = Literal["single", "all_best"]
SplitStrategy = Literal["stratified", "random"]


class FeatureSpec(BaseModel):
    """Schema describing an input feature used by a trained pipeline."""

    name: str
    kind: Literal["numeric", "categorical"]
    nullable: bool = True
    default_value: Any = None
    min_value: float | None = None
    max_value: float | None = None
    median_value: float | None = None
    categories: list[str] | None = None


class ModelInfo(BaseModel):
    """Public metadata describing a registered ML model."""

    key: str
    name: str
    task_type: TaskType
    description: str


class SingleModelEvaluation(BaseModel):
    """Detailed evaluation metrics and Chart.js-ready diagnostic payloads."""

    model_key: str
    model_name: str
    task_type: TaskType
    train_rows: int
    test_rows: int
    dropped_target_rows: int
    dropped_feature_columns: list[str] = Field(default_factory=list)
    split_strategy: SplitStrategy
    warnings: list[str] = Field(default_factory=list)
    train_duration_ms: float
    training_time_sec: float = 0.0
    primary_metric_name: str
    primary_score: float | None = None
    metrics: dict[str, float | None] = Field(default_factory=dict)
    charts: dict[str, Any] = Field(default_factory=dict)


class LeaderboardEntry(BaseModel):
    """Summary evaluation entry for one model in All Models comparison mode."""

    rank: int | None = None
    model_key: str
    model_name: str
    status: Literal["success", "failed"]
    primary_metric_name: str
    primary_score: float | None = None
    summary_metrics: dict[str, float | None] = Field(default_factory=dict)
    train_duration_ms: float
    training_time_sec: float = 0.0
    error: str | None = None


class AllModelsComparisonResult(BaseModel):
    """Ranked summary leaderboard and comparison chart payload across all models."""

    task_type: TaskType
    primary_metric_name: str
    train_rows: int
    test_rows: int
    dropped_target_rows: int
    dropped_feature_columns: list[str] = Field(default_factory=list)
    split_strategy: SplitStrategy
    warnings: list[str] = Field(default_factory=list)
    best_model_key: str
    best_model_name: str
    best_model_score: float | None = None
    total_training_time_sec: float = 0.0
    leaderboard: list[LeaderboardEntry]
    comparison_chart: dict[str, Any] = Field(default_factory=dict)


class ModelArtifactMetadata(BaseModel):
    """Metadata persisted alongside a serialized Joblib pipeline bundle."""

    model_id: str
    dataset_id: str
    target_column: str
    task_type: TaskType
    model_key: str
    model_name: str
    mode: TrainingMode
    feature_schema: list[FeatureSpec]
    dropped_feature_columns: list[str] = Field(default_factory=list)
    class_labels: list[str] | None = None
    primary_metric_name: str
    primary_score: float | None = None


class ModelsListResponse(BaseModel):
    """Response containing available registered models filtered or grouped by task."""

    task_type: TaskType | None = None
    models: list[ModelInfo] | None = None
    by_task: dict[str, list[ModelInfo]]


class SingleTrainRequest(BaseModel):
    """Request payload for training a single model."""

    dataset_id: str = Field(..., min_length=1)
    target_column: str = Field(..., min_length=1)
    task_type: TaskType
    model_key: str = Field(..., min_length=1)
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)


class SingleTrainResponse(BaseModel):
    """Response returned after Single Model training and artifact persistence."""

    model_id: str
    dataset_id: str
    target_column: str
    task_type: TaskType
    mode: Literal["single"] = "single"
    feature_schema: list[FeatureSpec]
    class_labels: list[str] | None = None
    evaluation: SingleModelEvaluation


class AllModelsTrainRequest(BaseModel):
    """Request payload for sequential All Models comparison training."""

    dataset_id: str = Field(..., min_length=1)
    target_column: str = Field(..., min_length=1)
    task_type: TaskType
    test_size: float = Field(default=0.2, ge=0.1, le=0.5)


class AllModelsTrainResponse(BaseModel):
    """Response returned after All Models comparison and #1 best-model persistence."""

    best_model_id: str
    dataset_id: str
    target_column: str
    task_type: TaskType
    mode: Literal["all_best"] = "all_best"
    feature_schema: list[FeatureSpec]
    class_labels: list[str] | None = None
    comparison: AllModelsComparisonResult
