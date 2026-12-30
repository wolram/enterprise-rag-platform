"""Unit tests for the retrieval HTTP endpoint and shared error handling."""

from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_platform.api.errors import error_responses, register_exception_handlers
from rag_platform.api.middleware import register_request_logging
from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.application.services import ApplicationServices
from rag_platform.config import Settings
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import Chunk
from rag_platform.domain.entities.search import SearchFilters, SearchResult
from rag_platform.domain.exceptions import (
    DomainError,
    EmbeddingError,
    SearchError,
    StorageError,
)
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository
from rag_platform.main import create_app
from tests.support import RecordingVectorStore, StubEmbeddingProvider

DOCUMENT_ID = "11111111-1111-5111-8111-111111111111"


def _chunk() -> Chunk:
    return Chunk(
        id="chunk-1",
        document_id=DOCUMENT_ID,
        chunk_index=2,
        text="retrieved text",
        page=3,
        filename="guide.pdf",
        content_hash="a" * 64,
    )


def _search_app(
    *,
    provider: StubEmbeddingProvider | None = None,
    store: RecordingVectorStore | None = None,
) -> tuple[FastAPI, StubEmbeddingProvider, RecordingVectorStore]:
    resolved_provider = provider or StubEmbeddingProvider()
    resolved_store = store or RecordingVectorStore()
    repository = InMemoryDocumentRepository(dimension=resolved_provider.dimension)
    services = ApplicationServices(
        ingestion=IngestionService(
            loaders={},
            repository=repository,
            chunking=ChunkingConfig(),
            embedding_provider=resolved_provider,
        ),
        search=SearchService(
            embedding_provider=resolved_provider,
            vector_store=resolved_store,
        ),
    )
    settings = Settings(_env_file=None, app_env="test", log_level="DEBUG")
    return create_app(settings, services=services), resolved_provider, resolved_store


def test_search_returns_ranked_results_and_forwards_filters() -> None:
    provider = StubEmbeddingProvider(dimension=2, query_embedding=(0.5, 0.5))
    store = RecordingVectorStore(results=[SearchResult(chunk=_chunk(), score=0.8125)])
    app, provider, store = _search_app(provider=provider, store=store)

    with TestClient(app) as client:
        response = client.post(
            "/search",
            json={
                "query": "  find me  ",
                "limit": 3,
                "filename": "guide.pdf",
                "document_id": DOCUMENT_ID,
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "query": "find me",
        "results": [
            {
                "chunk_id": "chunk-1",
                "document_id": DOCUMENT_ID,
                "chunk_index": 2,
                "text": "retrieved text",
                "page": 3,
                "filename": "guide.pdf",
                "content_hash": "a" * 64,
                "score": 0.8125,
            }
        ],
    }
    assert provider.query_calls == ["find me"]
    assert store.calls == [
        ((0.5, 0.5), 3, SearchFilters(filename="guide.pdf", document_id=DOCUMENT_ID))
    ]
    assert response.headers["X-Request-ID"]


def test_search_without_filters_passes_none_and_default_limit() -> None:
    store = RecordingVectorStore(results=[])
    app, provider, store = _search_app(store=store)

    with TestClient(app) as client:
        response = client.post("/search", json={"query": "hello"})

    assert response.status_code == 200
    assert response.json() == {"query": "hello", "results": []}
    assert provider.query_calls == ["hello"]
    assert store.calls == [((1.0, 0.0), 5, None)]


@pytest.mark.parametrize(
    ("payload", "field", "issue_type"),
    [
        ({}, "body.query", "missing"),
        ({"query": ""}, "body.query", "string_too_short"),
        ({"query": "hello", "limit": 0}, "body.limit", "greater_than_equal"),
        ({"query": "hello", "limit": 51}, "body.limit", "less_than_equal"),
        (
            {"query": "hello", "document_id": "not-a-uuid"},
            "body.document_id",
            "uuid_parsing",
        ),
        ({"query": "hello", "unexpected": True}, "body.unexpected", "extra_forbidden"),
    ],
)
def test_search_rejects_invalid_payloads_with_validation_envelope(
    payload: dict[str, object],
    field: str,
    issue_type: str,
) -> None:
    app, provider, store = _search_app()

    with TestClient(app) as client:
        response = client.post("/search", json=payload)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["message"] == "Request validation failed"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert any(
        issue["field"] == field and issue["type"] == issue_type for issue in error["details"]
    )
    assert provider.query_calls == []
    assert store.calls == []


def test_search_whitespace_query_returns_invalid_query_without_embedding() -> None:
    app, provider, store = _search_app()

    with TestClient(app) as client:
        response = client.post("/search", json={"query": "   "})

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_query"
    assert error["message"] == "Query must not be empty"
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert provider.query_calls == []
    assert store.calls == []


def test_search_query_embedding_failure_returns_503() -> None:
    provider = StubEmbeddingProvider(query_error=EmbeddingError("model unavailable"))
    app, _, store = _search_app(provider=provider)

    with TestClient(app) as client:
        response = client.post("/search", json={"query": "hello"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "embedding_unavailable"
    assert store.calls == []


def test_search_invalid_query_vector_returns_503() -> None:
    provider = StubEmbeddingProvider(dimension=2, query_embedding=(1.0, 0.0, 0.0))
    app, _, store = _search_app(provider=provider)

    with TestClient(app) as client:
        response = client.post("/search", json={"query": "hello"})

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "embedding_unavailable"
    assert store.calls == []


def test_search_storage_failure_returns_503() -> None:
    store = RecordingVectorStore(error=StorageError("vector store offline"))
    app, _, _ = _search_app(store=store)

    with TestClient(app) as client:
        response = client.post("/search", json={"query": "hello"})

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "storage_unavailable"
    assert error["message"] == "vector store offline"


@pytest.mark.parametrize(
    ("error", "status_code", "code"),
    [
        (SearchError("search backend failure"), 400, "search_error"),
        (DomainError("domain failure"), 400, "domain_error"),
    ],
)
def test_search_maps_remaining_domain_errors(
    error: Exception,
    status_code: int,
    code: str,
) -> None:
    store = RecordingVectorStore(error=error)
    app, _, _ = _search_app(store=store)

    with TestClient(app) as client:
        response = client.post("/search", json={"query": "hello"})

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["message"] == str(error)


def test_unknown_route_returns_404_envelope() -> None:
    app, _, _ = _search_app()

    with TestClient(app) as client:
        response = client.get("/missing")

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["message"] == "Not Found"
    assert error["details"] is None
    assert error["request_id"] == response.headers["X-Request-ID"]
    assert len(response.headers["X-Request-ID"]) == 32


def test_method_not_allowed_returns_405_envelope() -> None:
    app, _, _ = _search_app()

    with TestClient(app) as client:
        response = client.post("/health")

    assert response.status_code == 405
    error = response.json()["error"]
    assert error["code"] == "method_not_allowed"
    assert error["message"] == "Method Not Allowed"


def test_http_exception_with_non_string_detail_uses_generic_message() -> None:
    mini_app = FastAPI()
    register_exception_handlers(mini_app)
    register_request_logging(mini_app)

    @mini_app.get("/teapot")
    def teapot() -> None:
        detail: Any = {"reason": "teapot"}
        raise StarletteHTTPException(status_code=418, detail=detail)

    with TestClient(mini_app) as client:
        response = client.get("/teapot")

    assert response.status_code == 418
    error = response.json()["error"]
    assert error["code"] == "http_418"
    assert error["message"] == "Request failed"
    assert error["request_id"] == response.headers["X-Request-ID"]


def test_error_response_without_request_context_has_no_request_id() -> None:
    mini_app = FastAPI()
    register_exception_handlers(mini_app)

    @mini_app.get("/domain-error")
    def domain_error() -> None:
        raise DomainError("missing request context")

    with TestClient(mini_app) as client:
        response = client.get("/domain-error")

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "domain_error"
    assert body["error"]["request_id"] is None
    assert "X-Request-ID" not in response.headers


def test_error_responses_uses_generic_description_for_unmapped_status() -> None:
    responses = error_responses(418)

    assert responses[418]["description"] == "Error response"
