"""Custom single-row inference API route."""

from fastapi import APIRouter, Depends

from backend.core.config import Settings, get_settings
from backend.schemas.inference import PredictRequest, PredictResponse
from backend.services.inference_service import InferenceService

router = APIRouter(prefix="/api", tags=["inference"])


def get_inference_service(settings: Settings = Depends(get_settings)) -> InferenceService:
    """Dependency provider for InferenceService."""
    return InferenceService(settings)


@router.post("/predict", response_model=PredictResponse)
async def predict_single_row_endpoint(
    payload: PredictRequest,
    service: InferenceService = Depends(get_inference_service),
) -> PredictResponse:
    """Run custom single-row prediction using a persisted Joblib model pipeline."""
    return service.predict(payload)
