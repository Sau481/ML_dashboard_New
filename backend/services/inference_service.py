"""Application service for loading persisted Joblib models and running single-row inference."""

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.ml.inference import predict_from_bundle
from backend.schemas.inference import PredictRequest, PredictResponse
from backend.services.artifact_service import ArtifactService

logger = get_logger("inference_service")


class InferenceService:
    """Coordinate persisted model loading and custom single-row predictions."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.artifacts = ArtifactService(settings)

    def predict(self, request: PredictRequest) -> PredictResponse:
        """Load persisted Joblib bundle and return formatted single-row prediction."""
        bundle, metadata = self.artifacts.load_artifact(request.model_id)
        result = predict_from_bundle(bundle=bundle, raw_features=request.features)

        logger.info(
            "Inference executed: model_id=%s model_key=%s task=%s prediction=%s",
            metadata.model_id,
            metadata.model_key,
            metadata.task_type,
            result["prediction"],
        )

        return PredictResponse(
            model_id=metadata.model_id,
            model_key=metadata.model_key,
            model_name=metadata.model_name,
            task_type=metadata.task_type,
            target_column=metadata.target_column,
            prediction=result["prediction"],
            probabilities=result["probabilities"],
        )
