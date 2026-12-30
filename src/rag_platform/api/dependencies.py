"""FastAPI dependencies that expose application-scoped services and settings."""

from fastapi import Request

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.application.services import ApplicationServices
from rag_platform.config import Settings


def get_app_settings(request: Request) -> Settings:
    """Return the settings stored on the application state."""
    settings: Settings = request.app.state.settings
    return settings


def get_application_services(request: Request) -> ApplicationServices:
    """Return the application services stored on the application state."""
    services: ApplicationServices = request.app.state.services
    return services


def get_ingestion_service(request: Request) -> IngestionService:
    """Return the configured ingestion use case."""
    return get_application_services(request).ingestion


def get_search_service(request: Request) -> SearchService:
    """Return the configured retrieval use case."""
    return get_application_services(request).search
