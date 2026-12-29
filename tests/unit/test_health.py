"""Unit tests for the HTTP application and health endpoint."""

from fastapi.testclient import TestClient

from rag_platform import __version__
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


def test_openapi_schema_describes_health_endpoint() -> None:
    with _test_client() as client:
        response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["info"]["title"] == "Enterprise RAG Platform"
    assert schema["info"]["version"] == __version__
    assert "/health" in schema["paths"]


def test_docs_page_is_available() -> None:
    with _test_client() as client:
        response = client.get("/docs")

    assert response.status_code == 200
    assert "Swagger UI" in response.text


def test_settings_are_attached_to_application_state() -> None:
    settings = Settings(_env_file=None, app_env="test")

    application = create_app(settings)

    assert application.state.settings is settings
