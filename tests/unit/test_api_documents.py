"""Unit tests for the document ingestion HTTP endpoint."""

import hashlib
from collections.abc import Mapping, Sequence

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.application.services import ApplicationServices
from rag_platform.config import Settings
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import (
    DocumentFormat,
    IngestedDocument,
    LoadedPage,
)
from rag_platform.domain.exceptions import (
    DocumentParseError,
    DomainError,
    EmbeddingError,
    IngestionError,
    StorageError,
)
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository
from rag_platform.main import create_app
from tests.support import (
    RecordingLoader,
    RecordingVectorStore,
    StubEmbeddingProvider,
)


class ExplodingRepository:
    """Repository double whose save always raises the configured error."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        return None

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        raise self._error


def _app(
    *,
    loader: RecordingLoader | None = None,
    provider: StubEmbeddingProvider | None = None,
    repository: InMemoryDocumentRepository | ExplodingRepository | None = None,
    settings: Settings | None = None,
) -> tuple[FastAPI, RecordingLoader, StubEmbeddingProvider]:
    resolved_provider = provider or StubEmbeddingProvider()
    resolved_loader = loader or RecordingLoader()
    resolved_repository = repository or InMemoryDocumentRepository(
        dimension=resolved_provider.dimension
    )
    services = ApplicationServices(
        ingestion=IngestionService(
            loaders={
                DocumentFormat.PDF: resolved_loader,
                DocumentFormat.TXT: resolved_loader,
            },
            repository=resolved_repository,
            chunking=ChunkingConfig(chunk_size=200, chunk_overlap=0),
            embedding_provider=resolved_provider,
        ),
        search=SearchService(
            embedding_provider=resolved_provider,
            vector_store=RecordingVectorStore(),
        ),
    )
    resolved_settings = settings or Settings(_env_file=None, app_env="test", log_level="DEBUG")
    return create_app(resolved_settings, services=services), resolved_loader, resolved_provider


def test_upload_ingests_document_and_returns_201() -> None:
    app, loader, provider = _app()
    content = b"hello world"

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", content, "text/plain")},
        )

    assert response.status_code == 201
    body = response.json()
    assert body == {
        "document": {
            "id": body["document"]["id"],
            "filename": "notes.txt",
            "format": "txt",
            "content_hash": hashlib.sha256(content).hexdigest(),
            "chunk_count": 1,
        },
        "already_existed": False,
    }
    assert body["document"]["id"]
    assert loader.calls == [content]
    assert provider.document_calls == [["hello world"]]
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32
    int(request_id, 16)


def test_reupload_returns_200_with_existing_document_without_reprocessing() -> None:
    app, loader, provider = _app()
    content = b"same bytes"

    with TestClient(app) as client:
        first = client.post("/documents", files={"file": ("original.txt", content, "text/plain")})
        second = client.post("/documents", files={"file": ("copy.txt", content, "text/plain")})

    assert first.status_code == 201
    assert second.status_code == 200
    first_document = first.json()["document"]
    second_body = second.json()
    assert second_body["already_existed"] is True
    assert second_body["document"] == first_document
    assert second_body["document"]["filename"] == "original.txt"
    assert loader.calls == [content]
    assert provider.document_calls == [["hello world"]]


def test_upload_over_limit_is_rejected_with_413_before_loading() -> None:
    settings = Settings(
        _env_file=None,
        app_env="test",
        log_level="DEBUG",
        max_upload_bytes=4,
    )
    app, loader, provider = _app(settings=settings)

    with TestClient(app) as client:
        rejected = client.post(
            "/documents",
            files={"file": ("notes.txt", b"12345", "text/plain")},
        )
        accepted = client.post(
            "/documents",
            files={"file": ("notes.txt", b"1234", "text/plain")},
        )

    assert rejected.status_code == 413
    error = rejected.json()["error"]
    assert error["code"] == "payload_too_large"
    assert error["message"] == "File exceeds the maximum allowed size of 4 bytes"
    assert error["request_id"] == rejected.headers["X-Request-ID"]
    assert accepted.status_code == 201
    assert loader.calls == [b"1234"]
    assert provider.document_calls == [["hello world"]]


def test_upload_without_file_returns_validation_error() -> None:
    app, loader, _ = _app()

    with TestClient(app) as client:
        response = client.post("/documents")

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["message"] == "Request validation failed"
    assert body["error"]["request_id"] == response.headers["X-Request-ID"]
    assert body["error"]["details"]
    assert body["error"]["details"][0]["field"] == "body.file"
    assert body["error"]["details"][0]["type"] == "missing"
    assert loader.calls == []


def test_upload_unsupported_extension_returns_415() -> None:
    app, loader, _ = _app()

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("archive.zip", b"content", "application/zip")},
        )

    assert response.status_code == 415
    error = response.json()["error"]
    assert error["code"] == "unsupported_document_format"
    assert "Unsupported document extension '.zip'" in error["message"]
    assert loader.calls == []


def test_upload_invalid_filename_returns_400() -> None:
    app, loader, _ = _app()

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("..", b"content", "text/plain")},
        )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_document"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert loader.calls == []


def test_upload_parse_error_returns_422() -> None:
    loader = RecordingLoader(error=DocumentParseError("Could not parse PDF document"))
    app, _, provider = _app(loader=loader)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("report.pdf", b"not a pdf", "application/pdf")},
        )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "document_parse_error"
    assert error["message"] == "Could not parse PDF document"
    assert provider.document_calls == []


def test_upload_document_without_text_returns_422() -> None:
    loader = RecordingLoader(
        pages=(LoadedPage(page=1, text="  \n\t "),),
        document_format=DocumentFormat.PDF,
    )
    app, _, provider = _app(loader=loader)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("blank.pdf", b"blank", "application/pdf")},
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"
    assert provider.document_calls == []


def test_upload_embedding_failure_returns_503() -> None:
    provider = StubEmbeddingProvider(document_error=EmbeddingError("model weights unavailable"))
    app, _, _ = _app(provider=provider)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"content", "text/plain")},
        )

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "embedding_unavailable"
    assert error["message"] == "model weights unavailable"


def test_upload_storage_failure_returns_503() -> None:
    repository = ExplodingRepository(StorageError("database offline"))
    app, _, _ = _app(repository=repository)

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"content", "text/plain")},
        )

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "storage_unavailable"
    assert error["message"] == "database offline"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (IngestionError("ingestion base failure"), "ingestion_error"),
        (DomainError("generic domain failure"), "domain_error"),
    ],
)
def test_upload_maps_remaining_domain_errors_to_safe_responses(
    error: Exception,
    code: str,
) -> None:
    app, _, _ = _app(loader=RecordingLoader(error=error))

    with TestClient(app) as client:
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"content", "text/plain")},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["message"] == str(error)


def test_upload_unexpected_failure_returns_safe_500_with_request_id() -> None:
    repository = ExplodingRepository(RuntimeError("secret internal detail"))
    app, _, _ = _app(repository=repository)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(
            "/documents",
            files={"file": ("notes.txt", b"content", "text/plain")},
        )

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["message"] == "An unexpected error occurred"
    assert "secret internal detail" not in response.text
    request_id = response.headers["X-Request-ID"]
    assert len(request_id) == 32
    assert body["error"]["request_id"] == request_id
