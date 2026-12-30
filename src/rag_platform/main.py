"""FastAPI application entry point."""

import logging

from fastapi import FastAPI

from rag_platform import __version__
from rag_platform.api.router import api_router
from rag_platform.config import Settings, get_settings
from rag_platform.logging_config import configure_logging

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings)

    application = FastAPI(
        title=resolved_settings.app_name,
        description=(
            "A production-oriented Retrieval-Augmented Generation platform with "
            "modular providers, traceable sources, and automated evaluation."
        ),
        version=__version__,
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
    )
    application.state.settings = resolved_settings
    application.include_router(api_router)

    logger.info(
        "Application initialised",
        extra={"environment": resolved_settings.app_env, "version": __version__},
    )
    return application


app = create_app()
