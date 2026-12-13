"""Application service orchestrating dataset upload, profiling, and target analysis."""

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.ml.data_loader import load_dataframe_from_bytes, sanitize_records
from backend.ml.profiler import analyze_target, profile_dataframe
from backend.schemas.dataset import (
    DatasetUploadResponse,
    TargetAnalysis,
    TaskType,
)
from backend.services.storage import StorageService

logger = get_logger("dataset_service")


class DatasetService:
    """High-level operations for dataset ingestion and target profiling."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.storage = StorageService(settings)

    def ingest_upload(self, filename: str | None, content: bytes) -> DatasetUploadResponse:
        """Parse uploaded CSV/Excel bytes, persist dataset, and profile columns + default target."""
        df = load_dataframe_from_bytes(
            filename=filename,
            content=content,
            max_bytes=self.settings.max_upload_bytes,
        )
        safe_filename = filename or "uploaded_dataset"
        dataset_id = self.storage.save_dataset(df, original_filename=safe_filename)

        columns = [str(col) for col in df.columns]
        default_target = columns[-1]
        profiles = profile_dataframe(df)
        preview_rows = sanitize_records(df, limit=10)
        target_analysis = analyze_target(df, target_column=default_target)

        logger.info(
            "Dataset %s uploaded (%s): %d rows x %d cols, default_target='%s', suggested_task='%s'",
            dataset_id,
            safe_filename,
            df.shape[0],
            df.shape[1],
            default_target,
            target_analysis.suggested_task,
        )

        return DatasetUploadResponse(
            dataset_id=dataset_id,
            filename=safe_filename,
            row_count=int(df.shape[0]),
            column_count=int(df.shape[1]),
            columns=columns,
            default_target=default_target,
            profiles=profiles,
            preview_rows=preview_rows,
            target_analysis=target_analysis,
        )

    def analyze_dataset_target(
        self,
        dataset_id: str,
        target_column: str | None = None,
        task_type_override: TaskType | None = None,
    ) -> TargetAnalysis:
        """Analyze a specific (or default last) target column for an uploaded dataset."""
        df, _ = self.storage.load_dataset(dataset_id)
        resolved_target = target_column if target_column is not None else str(df.columns[-1])
        analysis = analyze_target(
            df=df,
            target_column=resolved_target,
            task_type_override=task_type_override,
        )
        logger.info(
            "Target analysis for dataset %s: target='%s', suggested='%s', selected='%s' (overridden=%s)",
            dataset_id,
            analysis.target_column,
            analysis.suggested_task,
            analysis.selected_task,
            analysis.is_overridden,
        )
        return analysis
