"""Centralized application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parents[2]
FRONTEND_DIR = BASE_DIR / "frontend"
ALLOWED_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class Settings(BaseSettings):
    """Application configuration with validated environment defaults."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ML Dashboard"
    app_version: str = "0.1.0"
    app_host: str = "127.0.0.1"
    app_port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"
    upload_dir: str = "uploads"
    artifact_dir: str = "artifacts"
    max_upload_mb: int = Field(default=50, ge=1, le=1024)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Ensure log_level matches a standard Python logging level."""
        normalized = value.strip().upper()
        if normalized not in ALLOWED_LOG_LEVELS:
            allowed = ", ".join(sorted(ALLOWED_LOG_LEVELS))
            raise ValueError(f"Invalid LOG_LEVEL '{value}'. Expected one of: {allowed}.")
        return normalized

    @field_validator("upload_dir", "artifact_dir")
    @classmethod
    def validate_non_empty_dir(cls, value: str) -> str:
        """Reject blank directory configuration values."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Directory setting cannot be empty.")
        return cleaned

    @property
    def upload_path(self) -> Path:
        """Resolved absolute path for uploaded datasets."""
        candidate = Path(self.upload_dir)
        return candidate if candidate.is_absolute() else BASE_DIR / candidate

    @property
    def artifact_path(self) -> Path:
        """Resolved absolute path for persisted model artifacts."""
        candidate = Path(self.artifact_dir)
        return candidate if candidate.is_absolute() else BASE_DIR / candidate

    @property
    def max_upload_bytes(self) -> int:
        """Maximum allowed upload payload size in bytes."""
        return self.max_upload_mb * 1024 * 1024

    def ensure_runtime_dirs(self) -> None:
        """Create runtime upload and artifact directories if missing."""
        self.upload_path.mkdir(parents=True, exist_ok=True)
        self.artifact_path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
