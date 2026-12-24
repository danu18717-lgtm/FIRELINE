"""FastAPI application entry point for FIRELINE."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.api.routes import router
from app.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import get_logger, setup_logging


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    setup_logging(settings.log_level)
    logger = get_logger("fireline.main")

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Modular offline-capable backend for FIRELINE (OOTY HACKS 2026).",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=settings.cors_allow_credentials,
        allow_methods=settings.cors_allow_methods,
        allow_headers=settings.cors_allow_headers,
    )

    register_exception_handlers(app)
    app.include_router(router)

    # A packaged build runs locally on one port without Node or a CDN.
    from app.config import BASE_DIR
    from fastapi.staticfiles import StaticFiles
    dist = BASE_DIR.parent / "frontend" / "dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True), name="dashboard")

    logger.info("FIRELINE backend initialized (version=%s)", settings.app_version)
    return app


app = create_app()
