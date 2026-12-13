"""Dataset upload and target profiling API routes."""

from fastapi import APIRouter, Depends, File, UploadFile

from backend.core.config import Settings, get_settings
from backend.schemas.dataset import (
    DatasetUploadResponse,
    TargetAnalysis,
    TargetAnalyzeRequest,
)
from backend.services.dataset_service import DatasetService

router = APIRouter(prefix="/api/datasets", tags=["datasets"])


def get_dataset_service(settings: Settings = Depends(get_settings)) -> DatasetService:
    """Dependency provider for DatasetService."""
    return DatasetService(settings)


@router.post("/upload", response_model=DatasetUploadResponse)
async def upload_dataset(
    file: UploadFile = File(...),
    service: DatasetService = Depends(get_dataset_service),
) -> DatasetUploadResponse:
    """Upload and profile a CSV or Excel dataset."""
    content = await file.read()
    return service.ingest_upload(filename=file.filename, content=content)


@router.post("/{dataset_id}/target", response_model=TargetAnalysis)
async def analyze_target_column(
    dataset_id: str,
    payload: TargetAnalyzeRequest,
    service: DatasetService = Depends(get_dataset_service),
) -> TargetAnalysis:
    """Analyze a target column and optionally validate a manual task-type override."""
    return service.analyze_dataset_target(
        dataset_id=dataset_id,
        target_column=payload.target_column,
        task_type_override=payload.task_type_override,
    )
