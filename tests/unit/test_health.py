"""Unit tests for the HTTP application and health endpoint."""

from fastapi.testclient import TestClient

from rag_platform import __version__
from rag_platform.application.services import ApplicationServices
from rag_platform.config import Settings
from rag_platform.main import create_app


def _test_client() -> TestClient:
    settings = Settings(
        _env_file=None,
        app_env="test",
        log_level="DEBUG",
    )
    return TestClient(create_app(settings))


def test_health_returns_service_metadata() -> None:
    with _test_client() as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "Enterprise RAG Platform",
        "version": __version__,
        "environment": "test",
    }


def test_openapi_schema_describes_public_endpoints() -> None:
    with _test_client() as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Enterprise RAG Platform"
    assert schema["info"]["version"] == __version__
    assert "/health" in schema["paths"]
    assert "/documents" in schema["paths"]
    assert "/search" in schema["paths"]
    assert "post" in schema["paths"]["/documents"]
    assert "post" in schema["paths"]["/search"]
    assert "ErrorResponse" in schema["components"]["schemas"]
    document_responses = schema["paths"]["/documents"]["post"]["responses"]
    search_responses = schema["paths"]["/search"]["post"]["responses"]
    assert document_responses["400"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ErrorResponse"
    )
    assert search_responses["422"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ErrorResponse"
    )


def test_docs_page_is_available() -> None:
    with _test_client() as client:
        response = client.get("/docs")

    assert response.status_code == 200
    assert "Swagger UI" in response.text


def test_settings_are_attached_to_application_state() -> None:
    settings = Settings(_env_file=None, app_env="test")

    application = create_app(settings)

    assert application.state.settings is settings
    assert isinstance(application.state.services, ApplicationServices)
