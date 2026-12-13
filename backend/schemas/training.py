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
