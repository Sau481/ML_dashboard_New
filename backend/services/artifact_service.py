"""Joblib artifact persistence and retrieval for trained ML pipelines."""

import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from fastapi import status
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

from backend.core.config import Settings
from backend.core.errors import AppError
from backend.schemas.dataset import TaskType
from backend.schemas.training import FeatureSpec, ModelArtifactMetadata, TrainingMode

MODEL_ID_PATTERN = re.compile(r"^[a-f0-9]{12,32}$")


class ArtifactService:
    """Persist and reload trained pipelines, encoders, and feature schemas under artifact_dir."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_runtime_dirs()

    def _validate_model_id(self, model_id: str) -> str:
        cleaned = model_id.strip()
        if not MODEL_ID_PATTERN.match(cleaned):
            raise AppError(
                message=f"Invalid model_id '{model_id}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="invalid_model_id",
            )
        return cleaned

    def _model_dir(self, model_id: str) -> Path:
        safe_id = self._validate_model_id(model_id)
        return self.settings.artifact_path / safe_id

    def save_artifact(
        self,
        dataset_id: str,
        target_column: str,
        task_type: TaskType,
        model_key: str,
        model_name: str,
        mode: TrainingMode,
        pipeline: Pipeline,
        label_encoder: LabelEncoder | None,
        feature_schema: list[FeatureSpec],
        dropped_feature_columns: list[str],
        class_labels: list[str] | None,
        primary_metric_name: str,
        primary_score: float | None,
    ) -> ModelArtifactMetadata:
        """Persist trained pipeline bundle with Joblib and write metadata JSON."""
        model_id = uuid4().hex[:16]
        model_dir = self._model_dir(model_id)
        model_dir.mkdir(parents=True, exist_ok=True)

        metadata = ModelArtifactMetadata(
            model_id=model_id,
            dataset_id=dataset_id,
            target_column=target_column,
            task_type=task_type,
            model_key=model_key,
            model_name=model_name,
            mode=mode,
            feature_schema=feature_schema,
            dropped_feature_columns=dropped_feature_columns,
            class_labels=class_labels,
            primary_metric_name=primary_metric_name,
            primary_score=primary_score,
        )

        bundle: dict[str, Any] = {
            "model_id": model_id,
            "pipeline": pipeline,
            "label_encoder": label_encoder,
            "task_type": task_type,
            "target_column": target_column,
            "class_labels": class_labels,
            "feature_schema": [spec.model_dump() for spec in feature_schema],
        }

        joblib.dump(bundle, model_dir / "bundle.joblib")
        (model_dir / "metadata.json").write_text(
            metadata.model_dump_json(indent=2), encoding="utf-8"
        )
        return metadata

    def load_metadata(self, model_id: str) -> ModelArtifactMetadata:
        """Load persisted metadata JSON without deserializing the Joblib pipeline."""
        model_dir = self._model_dir(model_id)
        meta_path = model_dir / "metadata.json"

        if not meta_path.is_file():
            raise AppError(
                message=f"Model artifact '{model_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="model_not_found",
            )

        return ModelArtifactMetadata.model_validate_json(
            meta_path.read_text(encoding="utf-8")
        )

    def load_artifact(self, model_id: str) -> tuple[dict[str, Any], ModelArtifactMetadata]:
        """Load persisted Joblib bundle and metadata JSON for a trained model."""
        model_dir = self._model_dir(model_id)
        bundle_path = model_dir / "bundle.joblib"
        meta_path = model_dir / "metadata.json"

        if not bundle_path.is_file() or not meta_path.is_file():
            raise AppError(
                message=f"Model artifact '{model_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="model_not_found",
            )

        bundle = joblib.load(bundle_path)
        metadata = ModelArtifactMetadata.model_validate_json(
            meta_path.read_text(encoding="utf-8")
        )
        return bundle, metadata
