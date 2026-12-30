"""In-memory document repository and vector store for tests and local use."""

import math
from collections.abc import Mapping, Sequence

from rag_platform.domain.entities.documents import Chunk, IngestedDocument
from rag_platform.domain.entities.embeddings import (
    Embedding,
    validate_document_embeddings,
    validate_embedding,
)
from rag_platform.domain.entities.search import SearchFilters, SearchResult

DEFAULT_EMBEDDING_DIMENSION = 384


class InMemoryDocumentRepository:
    """Content-addressed repository and exact cosine search for one process.

    It implements the same ``DocumentRepository`` and ``VectorStore`` contracts
    as the PostgreSQL + pgvector adapter. Data is intentionally not persisted
    across restarts.
    """

    def __init__(self, *, dimension: int = DEFAULT_EMBEDDING_DIMENSION) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be greater than zero")
        self._dimension = dimension
        self._documents: dict[str, IngestedDocument] = {}
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, Embedding] = {}

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        """Return the stored document for a content hash, if it exists."""
        return self._documents.get(content_hash)

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        """Persist a document once per content hash with validated embeddings."""
        if document.content_hash in self._documents:
            return False

        validated = validate_document_embeddings(
            document,
            embeddings,
            expected_dimension=self._dimension,
        )
        self._documents[document.content_hash] = document
        for chunk in document.chunks:
            self._chunks[chunk.id] = chunk
            self._embeddings[chunk.id] = validated[chunk.id]
        return True

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        """Return chunks ordered by descending cosine similarity."""
        if limit < 1:
            raise ValueError("limit must be greater than zero")
        query = validate_embedding(query_embedding, expected_dimension=self._dimension)

        results: list[SearchResult] = []
        for chunk_id, chunk in self._chunks.items():
            if filters is not None:
                if filters.filename is not None and chunk.filename != filters.filename:
                    continue
                if filters.document_id is not None and chunk.document_id != filters.document_id:
                    continue
            score = _cosine_similarity(query, self._embeddings[chunk_id])
            results.append(SearchResult(chunk=chunk, score=score))

        results.sort(key=lambda item: (-item.score, item.chunk.id))
        return results[:limit]

    def __len__(self) -> int:
        return len(self._documents)


def _cosine_similarity(left: Embedding, right: Embedding) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm)
