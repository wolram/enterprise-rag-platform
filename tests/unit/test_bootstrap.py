"""Unit tests for the local service composition."""

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.application.services import ApplicationServices
from rag_platform.bootstrap import build_local_services
from rag_platform.config import Settings
from rag_platform.main import create_app


def test_build_local_services_wires_real_services_without_network_access() -> None:
    settings = Settings(_env_file=None, app_env="test")

    services = build_local_services(settings)

    assert isinstance(services, ApplicationServices)
    assert isinstance(services.ingestion, IngestionService)
    assert isinstance(services.search, SearchService)


def test_create_app_accepts_injected_application_services() -> None:
    settings = Settings(_env_file=None, app_env="test")
    services = build_local_services(settings)

    application = create_app(settings, services=services)

    assert application.state.services is services
    assert application.state.settings is settings
