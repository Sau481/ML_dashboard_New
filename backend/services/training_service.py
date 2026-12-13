"""Application service orchestrating model listing, Single/All training, and artifact lookup."""

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.ml.profiler import analyze_target
from backend.ml.registry import list_models
from backend.ml.trainer import run_all_models, run_single_model
from backend.schemas.dataset import TaskType
from backend.schemas.training import (
    AllModelsTrainRequest,
    AllModelsTrainResponse,
    ModelArtifactMetadata,
    ModelsListResponse,
    SingleTrainRequest,
    SingleTrainResponse,
)
from backend.services.artifact_service import ArtifactService
from backend.services.storage import StorageService

logger = get_logger("training_service")


class TrainingService:
    """Coordinate dataset loading, target/task validation, training, and artifact saving."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.storage = StorageService(settings)
        self.artifacts = ArtifactService(settings)

    def get_available_models(self, task_type: TaskType | None = None) -> ModelsListResponse:
        """Return registered model definitions filtered by task_type or grouped for both tasks."""
        if task_type is not None:
            models = list_models(task_type)
            return ModelsListResponse(
                task_type=task_type,
                models=models,
                by_task={task_type: models},
            )

        by_task = {
            "classification": list_models("classification"),
            "regression": list_models("regression"),
        }
        return ModelsListResponse(task_type=None, models=None, by_task=by_task)

    def get_model_metadata(self, model_id: str) -> ModelArtifactMetadata:
        """Retrieve persisted artifact metadata and feature schema by model_id."""
        return self.artifacts.load_metadata(model_id)

    def train_single(self, request: SingleTrainRequest) -> SingleTrainResponse:
        """Train one selected model pipeline, persist artifact, and return detailed metrics/charts."""
        df, _ = self.storage.load_dataset(request.dataset_id)
        analyze_target(
            df=df,
            target_column=request.target_column,
            task_type_override=request.task_type,
        )

        evaluation, pipeline, prepared = run_single_model(
            df=df,
            target_column=request.target_column,
            task_type=request.task_type,
            model_key=request.model_key,
            test_size=request.test_size,
        )

        metadata = self.artifacts.save_artifact(
            dataset_id=request.dataset_id,
            target_column=request.target_column,
            task_type=request.task_type,
            model_key=evaluation.model_key,
            model_name=evaluation.model_name,
            mode="single",
            pipeline=pipeline,
            label_encoder=prepared.label_encoder,
            feature_schema=prepared.feature_schema,
            dropped_feature_columns=prepared.dropped_feature_columns,
            class_labels=prepared.class_labels,
            primary_metric_name=evaluation.primary_metric_name,
            primary_score=evaluation.primary_score,
        )

        logger.info(
            "Single model trained: model_id=%s dataset=%s task=%s key=%s %s=%s",
            metadata.model_id,
            request.dataset_id,
            request.task_type,
            evaluation.model_key,
            evaluation.primary_metric_name,
            evaluation.primary_score,
        )

        return SingleTrainResponse(
            model_id=metadata.model_id,
            dataset_id=request.dataset_id,
            target_column=request.target_column,
            task_type=request.task_type,
            feature_schema=prepared.feature_schema,
            class_labels=prepared.class_labels,
            evaluation=evaluation,
        )

    def train_all(self, request: AllModelsTrainRequest) -> AllModelsTrainResponse:
        """Train all task-appropriate models sequentially, rank them, and persist best model."""
        df, _ = self.storage.load_dataset(request.dataset_id)
        analyze_target(
            df=df,
            target_column=request.target_column,
            task_type_override=request.task_type,
        )

        comparison, best_pipeline, best_spec, prepared = run_all_models(
            df=df,
            target_column=request.target_column,
            task_type=request.task_type,
            test_size=request.test_size,
        )

        metadata = self.artifacts.save_artifact(
            dataset_id=request.dataset_id,
            target_column=request.target_column,
            task_type=request.task_type,
            model_key=best_spec.key,
            model_name=best_spec.name,
            mode="all_best",
            pipeline=best_pipeline,
            label_encoder=prepared.label_encoder,
            feature_schema=prepared.feature_schema,
            dropped_feature_columns=prepared.dropped_feature_columns,
            class_labels=prepared.class_labels,
            primary_metric_name=comparison.primary_metric_name,
            primary_score=comparison.best_model_score,
        )

        logger.info(
            "All models trained: best_model_id=%s dataset=%s task=%s best=%s %s=%s",
            metadata.model_id,
            request.dataset_id,
            request.task_type,
            best_spec.key,
            comparison.primary_metric_name,
            comparison.best_model_score,
        )

        return AllModelsTrainResponse(
            best_model_id=metadata.model_id,
            dataset_id=request.dataset_id,
            target_column=request.target_column,
            task_type=request.task_type,
            feature_schema=prepared.feature_schema,
            class_labels=prepared.class_labels,
            comparison=comparison,
        )
