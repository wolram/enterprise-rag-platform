"""Unit tests for the PostgreSQL + pgvector repository adapter using fakes."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any, cast

import psycopg
import pytest
from psycopg import Connection

from rag_platform.domain.entities.documents import Chunk, DocumentFormat, IngestedDocument
from rag_platform.domain.entities.embeddings import Embedding
from rag_platform.domain.entities.search import SearchFilters
from rag_platform.domain.exceptions import EmbeddingError, StorageError
from rag_platform.infrastructure.database import postgres as postgres_module
from rag_platform.infrastructure.database.postgres import PostgresDocumentRepository


class StubResult:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        return list(self._rows)


class StubCursor:
    def __init__(self, connection: "StubConnection") -> None:
        self._connection = connection

    def __enter__(self) -> "StubCursor":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None

    def executemany(self, sql: str, params: Sequence[tuple[Any, ...]]) -> None:
        self._connection.executemany_calls.append((sql, list(params)))


class StubConnection:
    def __init__(self) -> None:
        self.results: list[list[tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, Any]] = []
        self.executemany_calls: list[tuple[str, list[tuple[Any, ...]]]] = []

    def execute(self, sql: str, params: Any = None) -> StubResult:
        self.execute_calls.append((sql, params))
        rows = self.results.pop(0) if self.results else []
        return StubResult(rows)

    def cursor(self) -> StubCursor:
        return StubCursor(self)


def _repository(
    connection: StubConnection,
    *,
    results: list[list[tuple[Any, ...]]] | None = None,
    dimension: int = 2,
) -> tuple[PostgresDocumentRepository, list[str]]:
    if results is not None:
        connection.results.extend(results)
    dsns: list[str] = []

    @contextmanager
    def connect(dsn: str) -> Iterator[Connection[Any]]:
        dsns.append(dsn)
        yield cast(Connection[Any], connection)

    repository = PostgresDocumentRepository(
        "postgresql://test",
        dimension=dimension,
        connect=connect,
    )
    return repository, dsns


def _document() -> IngestedDocument:
    content_hash = "a" * 64
    return IngestedDocument(
        id="doc-1",
        filename="notes.pdf",
        format=DocumentFormat.PDF,
        content_hash=content_hash,
        chunks=(
            Chunk(
                id="chunk-1",
                document_id="doc-1",
                chunk_index=0,
                text="hello",
                page=1,
                filename="notes.pdf",
                content_hash=content_hash,
            ),
            Chunk(
                id="chunk-2",
                document_id="doc-1",
                chunk_index=1,
                text="world!",
                page=None,
                filename="notes.pdf",
                content_hash=content_hash,
            ),
        ),
    )


def _embeddings() -> dict[str, Embedding]:
    return {"chunk-1": (0.5, -1.25), "chunk-2": (1.0, 0.0)}


def test_save_inserts_document_and_chunks_transactionally() -> None:
    connection = StubConnection()
    repository, dsns = _repository(connection, results=[[("doc-1",)]])

    inserted = repository.save(_document(), _embeddings())

    assert inserted is True
    assert dsns == ["postgresql://test"]
    assert len(connection.execute_calls) == 1
    insert_document_sql, document_params = connection.execute_calls[0]
    assert "INSERT INTO documents" in insert_document_sql
    assert "ON CONFLICT (content_hash) DO NOTHING" in insert_document_sql
    assert document_params == ("doc-1", "notes.pdf", "pdf", "a" * 64)
    assert len(connection.executemany_calls) == 1
    insert_chunk_sql, rows = connection.executemany_calls[0]
    assert "INSERT INTO chunks" in insert_chunk_sql
    assert rows == [
        (
            "chunk-1",
            "doc-1",
            0,
            "hello",
            1,
            "notes.pdf",
            "a" * 64,
            5,
            "[0.5,-1.25]",
        ),
        (
            "chunk-2",
            "doc-1",
            1,
            "world!",
            None,
            "notes.pdf",
            "a" * 64,
            6,
            "[1.0,0.0]",
        ),
    ]


def test_save_returns_false_when_content_hash_exists() -> None:
    connection = StubConnection()
    repository, _ = _repository(connection, results=[[]])

    inserted = repository.save(_document(), _embeddings())

    assert inserted is False
    assert len(connection.execute_calls) == 1
    assert connection.executemany_calls == []


def test_save_validates_embeddings_before_opening_connection() -> None:
    connection = StubConnection()
    repository, dsns = _repository(connection)

    with pytest.raises(EmbeddingError, match="must match document chunks"):
        repository.save(_document(), {"chunk-1": (1.0, 0.0)})
    with pytest.raises(EmbeddingError, match="dimensions"):
        repository.save(
            _document(),
            {"chunk-1": (1.0, 0.0, 0.0), "chunk-2": (0.0, 1.0, 0.0)},
        )

    assert dsns == []
    assert connection.execute_calls == []


def test_invalid_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="dimension"):
        PostgresDocumentRepository("postgresql://test", dimension=0)


def test_find_by_content_hash_returns_none_when_missing() -> None:
    connection = StubConnection()
    repository, _ = _repository(connection, results=[[]])

    assert repository.find_by_content_hash("a" * 64) is None
    assert len(connection.execute_calls) == 1
    find_sql, params = connection.execute_calls[0]
    assert "FROM documents" in find_sql
    assert params == ("a" * 64,)


def test_find_by_content_hash_reconstructs_document_and_ordered_chunks() -> None:
    connection = StubConnection()
    repository, _ = _repository(
        connection,
        results=[
            [("doc-1", "notes.pdf", "pdf", "a" * 64)],
            [
                ("chunk-1", "doc-1", 0, "hello", 1, "notes.pdf", "a" * 64),
                ("chunk-2", "doc-1", 1, "world!", None, "notes.pdf", "a" * 64),
            ],
        ],
    )

    document = repository.find_by_content_hash("a" * 64)

    assert document == _document()
    assert len(connection.execute_calls) == 2
    chunks_sql, chunk_params = connection.execute_calls[1]
    assert "FROM chunks" in chunks_sql
    assert "ORDER BY chunk_index ASC" in chunks_sql
    assert chunk_params == ("doc-1",)


def test_search_without_filters_returns_scored_chunks() -> None:
    connection = StubConnection()
    repository, _ = _repository(
        connection,
        results=[
            [
                ("chunk-1", "doc-1", 0, "hello", 1, "notes.pdf", "a" * 64, 0.95),
                ("chunk-2", "doc-1", 1, "world!", None, "notes.pdf", "a" * 64, 0.25),
            ]
        ],
    )

    results = repository.search((1.0, 0.0), limit=2)

    assert [result.chunk.id for result in results] == ["chunk-1", "chunk-2"]
    assert results[0].score == 0.95
    assert results[0].chunk.page == 1
    assert results[1].chunk.page is None
    search_sql, params = connection.execute_calls[0]
    assert "1 - (embedding <=> %s::vector) AS score" in search_sql
    assert "FROM chunks ORDER BY score DESC, id ASC LIMIT %s" in search_sql
    assert params == ["[1.0,0.0]", 2]


def test_search_with_filename_filter() -> None:
    connection = StubConnection()
    repository, _ = _repository(connection, results=[[]])

    results = repository.search(
        (1.0, 0.0),
        limit=3,
        filters=SearchFilters(filename="notes.pdf"),
    )

    assert results == []
    search_sql, params = connection.execute_calls[0]
    assert "FROM chunks WHERE filename = %s" in search_sql
    assert params == ["[1.0,0.0]", "notes.pdf", 3]


def test_search_with_document_filter() -> None:
    connection = StubConnection()
    repository, _ = _repository(connection, results=[[]])

    repository.search((1.0, 0.0), filters=SearchFilters(document_id="doc-1"))

    search_sql, params = connection.execute_calls[0]
    assert "FROM chunks WHERE document_id = %s" in search_sql
    assert params == ["[1.0,0.0]", "doc-1", 5]


def test_search_with_both_filters() -> None:
    connection = StubConnection()
    repository, _ = _repository(connection, results=[[]])

    repository.search(
        (1.0, 0.0),
        limit=4,
        filters=SearchFilters(filename="notes.pdf", document_id="doc-1"),
    )

    search_sql, params = connection.execute_calls[0]
    assert "WHERE filename = %s AND document_id = %s" in search_sql
    assert params == ["[1.0,0.0]", "notes.pdf", "doc-1", 4]


def test_search_validates_limit_and_query_embedding() -> None:
    connection = StubConnection()
    repository, dsns = _repository(connection, dimension=3)

    with pytest.raises(ValueError, match="limit"):
        repository.search((1.0, 0.0, 0.0), limit=0)
    with pytest.raises(EmbeddingError, match="dimensions"):
        repository.search((1.0, 0.0))
    with pytest.raises(EmbeddingError, match="zero vector"):
        repository.search((0.0, 0.0, 0.0))

    assert dsns == []
    assert connection.execute_calls == []


def _run_repository_operation(
    repository: PostgresDocumentRepository,
    operation: str,
) -> object:
    if operation == "find":
        return repository.find_by_content_hash("a" * 64)
    if operation == "save":
        return repository.save(_document(), _embeddings())
    return repository.search((1.0, 0.0))


@pytest.mark.parametrize(
    ("operation", "message"),
    [
        ("find", "Could not load stored document"),
        ("save", "Could not persist document"),
        ("search", "Could not search stored chunks"),
    ],
)
def test_database_errors_are_wrapped_in_storage_error(operation: str, message: str) -> None:
    class FailingConnection(StubConnection):
        def execute(self, sql: str, params: Any = None) -> StubResult:
            raise psycopg.OperationalError("database unavailable")

    connection = FailingConnection()
    repository, _ = _repository(connection)

    with pytest.raises(StorageError, match=message):
        _run_repository_operation(repository, operation)


def test_unexpected_connection_errors_are_not_masked() -> None:
    class FailingConnection(StubConnection):
        def execute(self, sql: str, params: Any = None) -> StubResult:
            raise RuntimeError("unexpected bug")

    connection = FailingConnection()
    repository, _ = _repository(connection)

    with pytest.raises(RuntimeError, match="unexpected bug"):
        repository.find_by_content_hash("a" * 64)


def test_default_connect_factory_wraps_psycopg_connect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[str, int]] = []
    sentinel = object()

    def fake_connect(dsn: str, *, connect_timeout: int) -> object:
        captured.append((dsn, connect_timeout))
        return sentinel

    monkeypatch.setattr(
        "rag_platform.infrastructure.database.postgres.psycopg.connect",
        fake_connect,
    )

    result = postgres_module._open_connection("postgresql://test")

    assert result is sentinel
    assert captured == [("postgresql://test", 5)]
