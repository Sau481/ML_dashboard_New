"""Disk persistence service for uploaded datasets and metadata."""

import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

from fastapi import status
import pandas as pd

from backend.core.config import Settings
from backend.core.errors import AppError

DATASET_ID_PATTERN = re.compile(r"^[a-f0-9]{12,32}$")


class StorageService:
    """Manage dataset persistence under the configured upload directory."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_runtime_dirs()

    def _validate_dataset_id(self, dataset_id: str) -> str:
        cleaned = dataset_id.strip()
        if not DATASET_ID_PATTERN.match(cleaned):
            raise AppError(
                message=f"Invalid dataset_id '{dataset_id}'.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="invalid_dataset_id",
            )
        return cleaned

    def _dataset_pickle_path(self, dataset_id: str) -> Path:
        safe_id = self._validate_dataset_id(dataset_id)
        return self.settings.upload_path / f"{safe_id}.pkl"

    def _dataset_meta_path(self, dataset_id: str) -> Path:
        safe_id = self._validate_dataset_id(dataset_id)
        return self.settings.upload_path / f"{safe_id}.meta.json"

    def save_dataset(self, df: pd.DataFrame, original_filename: str) -> str:
        """Persist parsed DataFrame and safe metadata, returning generated dataset_id."""
        dataset_id = uuid4().hex[:16]
        self.settings.ensure_runtime_dirs()

        df.to_pickle(self._dataset_pickle_path(dataset_id))
        metadata: dict[str, Any] = {
            "dataset_id": dataset_id,
            "filename": Path(original_filename).name,
            "row_count": int(df.shape[0]),
            "column_count": int(df.shape[1]),
            "columns": [str(col) for col in df.columns],
        }
        self._dataset_meta_path(dataset_id).write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        return dataset_id

    def load_dataset(self, dataset_id: str) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Load persisted DataFrame and metadata for a dataset_id."""
        pickle_path = self._dataset_pickle_path(dataset_id)
        meta_path = self._dataset_meta_path(dataset_id)
        if not pickle_path.is_file() or not meta_path.is_file():
            raise AppError(
                message=f"Dataset '{dataset_id}' was not found.",
                status_code=status.HTTP_404_NOT_FOUND,
                error_code="dataset_not_found",
            )

        df = pd.read_pickle(pickle_path)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return df, metadata
