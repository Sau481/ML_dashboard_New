"""Safe CSV and Excel loading, validation, and JSON sanitization utilities."""

from io import BytesIO
import math
from pathlib import Path
from typing import Any
import zipfile

from fastapi import status
import numpy as np
import pandas as pd

from backend.core.errors import AppError

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MIN_ROWS = 2
MIN_COLUMNS = 2


def sanitize_value(value: Any) -> Any:
    """Convert numpy/pandas scalars and non-finite floats into JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if isinstance(value, str):
        return value
    return str(value)


def sanitize_records(df: pd.DataFrame, limit: int = 10) -> list[dict[str, Any]]:
    """Return up to `limit` DataFrame rows with all values sanitized for JSON."""
    preview = df.head(limit)
    records: list[dict[str, Any]] = []
    for _, row in preview.iterrows():
        records.append({str(col): sanitize_value(row[col]) for col in preview.columns})
    return records


def validate_upload_metadata(filename: str | None, content: bytes, max_bytes: int) -> str:
    """Validate uploaded filename extension and byte size; return normalized extension."""
    if not filename or not filename.strip():
        raise AppError(
            message="Uploaded file must have a valid filename.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="missing_filename",
        )

    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise AppError(
            message=f"Unsupported file format '{ext or 'none'}'. Allowed formats: {allowed_str}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="unsupported_file_type",
            details={"filename": filename, "allowed_extensions": sorted(ALLOWED_EXTENSIONS)},
        )

    if len(content) == 0:
        raise AppError(
            message="Uploaded file is empty (0 bytes).",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="empty_file",
        )

    if len(content) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise AppError(
            message=f"File exceeds the maximum allowed size of {max_mb} MB.",
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="file_too_large",
            details={"size_bytes": len(content), "max_bytes": max_bytes},
        )

    return ext


def _normalize_headers(columns: pd.Index) -> list[str]:
    """Strip whitespace, fill blank headers, and deduplicate column names."""
    seen: dict[str, int] = {}
    normalized: list[str] = []
    for idx, raw_col in enumerate(columns):
        base = str(raw_col).strip() if raw_col is not None else ""
        if not base or base.lower() == "nan":
            base = f"column_{idx + 1}"
        if base in seen:
            seen[base] += 1
            candidate = f"{base}_{seen[base]}"
            while candidate in seen:
                seen[base] += 1
                candidate = f"{base}_{seen[base]}"
            seen[candidate] = 1
            normalized.append(candidate)
        else:
            seen[base] = 1
            normalized.append(base)
    return normalized


def _read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Parse CSV bytes trying UTF-8 first with latin-1 fallback."""
    if b"\x00" in content:
        raise AppError(
            message="CSV file appears to be binary or contains null bytes.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="corrupt_csv",
        )

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(BytesIO(content), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise AppError(
                message="CSV file contains no readable rows or headers.",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="empty_dataset",
            ) from exc
        except (pd.errors.ParserError, UnicodeError, ValueError, OSError) as exc:
            raise AppError(
                message=f"Failed to parse CSV file: {exc}",
                status_code=status.HTTP_400_BAD_REQUEST,
                error_code="corrupt_csv",
            ) from exc

    raise AppError(
        message=f"Unable to decode CSV file encoding: {last_error}",
        status_code=status.HTTP_400_BAD_REQUEST,
        error_code="invalid_encoding",
    )


def _read_excel_bytes(content: bytes, ext: str) -> pd.DataFrame:
    """Parse Excel bytes (.xlsx via openpyxl, .xls if engine available)."""
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"
    try:
        return pd.read_excel(BytesIO(content), engine=engine)
    except ImportError as exc:
        raise AppError(
            message=f"Excel engine '{engine}' is not available for '{ext}' files. Please convert to .xlsx or .csv.",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="unsupported_excel_engine",
        ) from exc
    except Exception as exc:
        raise AppError(
            message=f"Failed to parse Excel file: {exc}",
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="corrupt_excel",
        ) from exc


def load_dataframe_from_bytes(filename: str | None, content: bytes, max_bytes: int) -> pd.DataFrame:
    """Validate and parse uploaded CSV/Excel bytes into a clean DataFrame."""
    ext = validate_upload_metadata(filename, content, max_bytes)
    df = _read_csv_bytes(content) if ext == ".csv" else _read_excel_bytes(content, ext)

    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all").reset_index(drop=True)
    df.columns = _normalize_headers(df.columns)

    if df.shape[0] < MIN_ROWS or df.shape[1] < MIN_COLUMNS:
        raise AppError(
            message=(
                f"Dataset must contain at least {MIN_ROWS} non-empty rows and "
                f"{MIN_COLUMNS} non-empty columns (got {df.shape[0]} rows, {df.shape[1]} columns)."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="insufficient_dataset_shape",
            details={"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        )

    return df
