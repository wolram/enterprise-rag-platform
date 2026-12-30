"""PostgreSQL + pgvector repository for documents, chunks, and embeddings."""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

import psycopg
from psycopg import Connection

from rag_platform.domain.entities.documents import (
    Chunk,
    DocumentFormat,
    IngestedDocument,
)
from rag_platform.domain.entities.embeddings import (
    Embedding,
    validate_document_embeddings,
    validate_embedding,
)
from rag_platform.domain.entities.search import SearchFilters, SearchResult
from rag_platform.domain.exceptions import StorageError

DEFAULT_EMBEDDING_DIMENSION = 384

ConnectionFactory = Callable[[str], AbstractContextManager[Connection[Any]]]

_INSERT_DOCUMENT_SQL = """
    INSERT INTO documents (id, filename, format, content_hash)
    VALUES (%s, %s, %s, %s)
    ON CONFLICT (content_hash) DO NOTHING
    RETURNING id
"""

_INSERT_CHUNK_SQL = """
    INSERT INTO chunks (
        id,
        document_id,
        chunk_index,
        text,
        page,
        filename,
        content_hash,
        character_count,
        embedding
    )
    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
"""

_FIND_DOCUMENT_SQL = """
    SELECT id::text, filename, format, content_hash
    FROM documents
    WHERE content_hash = %s
"""

_FIND_CHUNKS_SQL = """
    SELECT id::text, document_id::text, chunk_index, text, page, filename, content_hash
    FROM chunks
    WHERE document_id = %s
    ORDER BY chunk_index ASC
"""


def _open_connection(dsn: str) -> AbstractContextManager[Connection[Any]]:
    return psycopg.connect(dsn, connect_timeout=5)


class PostgresDocumentRepository:
    """Persist documents/chunks transactionally and run exact cosine search."""

    def __init__(
        self,
        dsn: str,
        *,
        dimension: int = DEFAULT_EMBEDDING_DIMENSION,
        connect: ConnectionFactory | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero")
        self._dsn = dsn
        self._dimension = dimension
        self._connect = connect or _open_connection

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        """Insert a document and its chunks in one transaction.

        Return ``True`` when the document was inserted or ``False`` when its
        content hash already exists. Chunk rows are written only after the
        document row is inserted, so a conflict leaves existing data untouched.
        """
        validated = validate_document_embeddings(
            document,
            embeddings,
            expected_dimension=self._dimension,
        )
        rows: list[tuple[Any, ...]] = [
            (
                chunk.id,
                chunk.document_id,
                chunk.chunk_index,
                chunk.text,
                chunk.page,
                chunk.filename,
                chunk.content_hash,
                len(chunk.text),
                _format_vector(validated[chunk.id]),
            )
            for chunk in document.chunks
        ]

        try:
            with self._connect(self._dsn) as connection:
                inserted = connection.execute(
                    _INSERT_DOCUMENT_SQL,
                    (
                        document.id,
                        document.filename,
                        document.format.value,
                        document.content_hash,
                    ),
                ).fetchone()
                if inserted is None:
                    return False
                with connection.cursor() as cursor:
                    cursor.executemany(_INSERT_CHUNK_SQL, rows)
        except psycopg.Error as exc:
            raise StorageError("Could not persist document") from exc
        return True

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        """Return the stored document and ordered chunks for a content hash."""
        try:
            with self._connect(self._dsn) as connection:
                row = connection.execute(_FIND_DOCUMENT_SQL, (content_hash,)).fetchone()
                if row is None:
                    return None
                chunk_rows = connection.execute(_FIND_CHUNKS_SQL, (row[0],)).fetchall()
        except psycopg.Error as exc:
            raise StorageError("Could not load stored document") from exc
        return IngestedDocument(
            id=str(row[0]),
            filename=str(row[1]),
            format=DocumentFormat(str(row[2])),
            content_hash=str(row[3]),
            chunks=tuple(_row_to_chunk(chunk_row) for chunk_row in chunk_rows),
        )

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        """Run exact cosine similarity search with optional metadata filters."""
        if limit < 1:
            raise ValueError("limit must be greater than zero")
        query = validate_embedding(query_embedding, expected_dimension=self._dimension)

        clauses: list[str] = []
        params: list[Any] = [_format_vector(query)]
        if filters is not None:
            if filters.filename is not None:
                clauses.append("filename = %s")
                params.append(filters.filename)
            if filters.document_id is not None:
                clauses.append("document_id = %s")
                params.append(filters.document_id)
        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT id::text, document_id::text, chunk_index, text, page, filename, "
            "content_hash, 1 - (embedding <=> %s::vector) AS score "
            f"FROM chunks{where_sql} "
            "ORDER BY score DESC, id ASC LIMIT %s"
        )
        params.append(limit)

        try:
            with self._connect(self._dsn) as connection:
                rows = connection.execute(sql, params).fetchall()
        except psycopg.Error as exc:
            raise StorageError("Could not search stored chunks") from exc
        return [SearchResult(chunk=_row_to_chunk(row), score=float(row[7])) for row in rows]


def _format_vector(embedding: Embedding) -> str:
    return "[" + ",".join(repr(value) for value in embedding) + "]"


def _row_to_chunk(row: tuple[Any, ...]) -> Chunk:
    page_value = row[4]
    page = int(page_value) if page_value is not None else None
    return Chunk(
        id=str(row[0]),
        document_id=str(row[1]),
        chunk_index=int(row[2]),
        text=str(row[3]),
        page=page,
        filename=str(row[5]),
        content_hash=str(row[6]),
    )
