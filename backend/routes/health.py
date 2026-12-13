"""Health check endpoint."""

from fastapi import APIRouter

router = APIRouter(tags=["health"])


@router.get("/health")
@router.get("/api/health", include_in_schema=False)
async def health_check() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok"}
