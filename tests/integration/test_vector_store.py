"""Integration tests for PostgreSQL + pgvector persistence and search."""

import hashlib
from typing import Any

import pytest
from psycopg import Connection

from rag_platform.config import Settings
from rag_platform.domain.entities.documents import Chunk, DocumentFormat, IngestedDocument
from rag_platform.domain.entities.search import SearchFilters
from rag_platform.infrastructure.database.migrate import apply_migrations
from rag_platform.infrastructure.database.postgres import PostgresDocumentRepository


def _vector(axis: int) -> tuple[float, ...]:
    return tuple(1.0 if index == axis else 0.0 for index in range(384))


def _document() -> IngestedDocument:
    content_hash = hashlib.sha256(b"integration-vector-document").hexdigest()
    return IngestedDocument(
        id="11111111-1111-5111-8111-111111111111",
        filename="guide.pdf",
        format=DocumentFormat.PDF,
        content_hash=content_hash,
        chunks=(
            Chunk(
                id="22222222-2222-5222-8222-222222222221",
                document_id="11111111-1111-5111-8111-111111111111",
                chunk_index=0,
                text="first page chunk",
                page=1,
                filename="guide.pdf",
                content_hash=content_hash,
            ),
            Chunk(
                id="22222222-2222-5222-8222-222222222222",
                document_id="11111111-1111-5111-8111-111111111111",
                chunk_index=1,
                text="second page chunk",
                page=2,
                filename="guide.pdf",
                content_hash=content_hash,
            ),
        ),
    )


def test_postgres_repository_persists_searches_and_filters_documents(
    db_connection: Connection[Any],
) -> None:
    apply_migrations(db_connection)
    db_connection.execute("TRUNCATE chunks, documents")
    db_connection.commit()

    settings = Settings()
    repository = PostgresDocumentRepository(
        settings.database_url,
        dimension=settings.embedding_dimension,
    )
    document = _document()
    embeddings = {
        document.chunks[0].id: _vector(0),
        document.chunks[1].id: _vector(1),
    }

    assert repository.save(document, embeddings) is True
    assert repository.save(document, embeddings) is False
    assert repository.find_by_content_hash(document.content_hash) == document

    document_count = db_connection.execute("SELECT count(*) FROM documents").fetchone()
    chunk_count = db_connection.execute("SELECT count(*) FROM chunks").fetchone()
    assert document_count is not None
    assert document_count[0] == 1
    assert chunk_count is not None
    assert chunk_count[0] == 2

    results = repository.search(_vector(0), limit=5)
    assert [result.chunk.id for result in results] == [
        document.chunks[0].id,
        document.chunks[1].id,
    ]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.0, abs=1e-6)
    assert results[0].chunk.page == 1

    filtered = repository.search(
        _vector(1),
        limit=5,
        filters=SearchFilters(filename="guide.pdf"),
    )
    assert [result.chunk.id for result in filtered] == [
        document.chunks[1].id,
        document.chunks[0].id,
    ]

    missing_filter = repository.search(
        _vector(0),
        filters=SearchFilters(document_id="33333333-3333-5333-8333-333333333333"),
    )
    assert missing_filter == []
