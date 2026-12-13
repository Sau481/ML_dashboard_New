"""FastAPI application entry point and static frontend wiring."""

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.core.config import FRONTEND_DIR, Settings, get_settings
from backend.core.errors import register_exception_handlers
from backend.core.logging import configure_logging
from backend.routes.health import router as health_router
from backend.routes.predict import router as predict_router
from backend.routes.train import router as train_router
from backend.routes.upload import router as upload_router


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the ML Dashboard FastAPI application."""
    active_settings = settings or get_settings()
    logger = configure_logging(active_settings.log_level)
    active_settings.ensure_runtime_dirs()

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description="No-code machine learning dashboard for tabular datasets.",
    )

    register_exception_handlers(application)
    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: active_settings
    application.include_router(health_router)
    application.include_router(upload_router)
    application.include_router(train_router)
    application.include_router(predict_router)

    css_dir = FRONTEND_DIR / "css"
    js_dir = FRONTEND_DIR / "js"
    if css_dir.is_dir():
        application.mount("/css", StaticFiles(directory=str(css_dir)), name="css")
    if js_dir.is_dir():
        application.mount("/js", StaticFiles(directory=str(js_dir)), name="js")

    @application.get("/", include_in_schema=False)
    async def serve_index() -> FileResponse:
        """Serve the frontend dashboard shell."""
        return FileResponse(FRONTEND_DIR / "index.html")

    logger.info(
        "%s v%s initialized (host=%s, port=%s)",
        active_settings.app_name,
        active_settings.app_version,
        active_settings.app_host,
        active_settings.app_port,
    )
    return application


app = create_app()
