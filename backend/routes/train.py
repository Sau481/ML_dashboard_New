"""Model catalog, artifact lookup, and Single / All Models training API routes."""

from fastapi import APIRouter, Depends, Query

from backend.core.config import Settings, get_settings
from backend.schemas.dataset import TaskType
from backend.schemas.training import (
    AllModelsTrainRequest,
    AllModelsTrainResponse,
    ModelArtifactMetadata,
    ModelsListResponse,
    SingleTrainRequest,
    SingleTrainResponse,
)
from backend.services.training_service import TrainingService

router = APIRouter(prefix="/api", tags=["training"])


def get_training_service(settings: Settings = Depends(get_settings)) -> TrainingService:
    """Dependency provider for TrainingService."""
    return TrainingService(settings)


@router.get("/models", response_model=ModelsListResponse)
async def list_registered_models(
    task_type: TaskType | None = Query(default=None),
    service: TrainingService = Depends(get_training_service),
) -> ModelsListResponse:
    """List available ML models, optionally filtered by classification or regression."""
    return service.get_available_models(task_type=task_type)


@router.get("/models/{model_id}", response_model=ModelArtifactMetadata)
async def get_model_artifact_metadata(
    model_id: str,
    service: TrainingService = Depends(get_training_service),
) -> ModelArtifactMetadata:
    """Return metadata and feature schema for a persisted trained model."""
    return service.get_model_metadata(model_id)


@router.post("/train/single", response_model=SingleTrainResponse)
async def train_single_model_endpoint(
    payload: SingleTrainRequest,
    service: TrainingService = Depends(get_training_service),
) -> SingleTrainResponse:
    """Train a single selected model, persist its pipeline, and return detailed diagnostics."""
    return service.train_single(payload)


@router.post("/train/all", response_model=AllModelsTrainResponse)
async def train_all_models_endpoint(
    payload: AllModelsTrainRequest,
    service: TrainingService = Depends(get_training_service),
) -> AllModelsTrainResponse:
    """Train all applicable models sequentially, rank them, and persist the best pipeline."""
    return service.train_all(payload)
