"""Retrieval use case: embed a query and search stored chunks."""

from rag_platform.domain.entities.embeddings import validate_embedding
from rag_platform.domain.entities.search import SearchFilters, SearchResult
from rag_platform.domain.exceptions import InvalidQueryError
from rag_platform.domain.interfaces.embedding_provider import EmbeddingProvider
from rag_platform.domain.interfaces.vector_store import VectorStore


class SearchService:
    """Coordinate query embedding and similarity search through domain ports."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        """Return the chunks most similar to a non-empty query."""
        cleaned_query = query.strip()
        if not cleaned_query:
            raise InvalidQueryError("Query must not be empty")
        if limit < 1:
            raise InvalidQueryError("Search limit must be greater than zero")

        query_embedding = validate_embedding(
            self._embedding_provider.embed_query(cleaned_query),
            expected_dimension=self._embedding_provider.dimension,
        )
        return self._vector_store.search(
            query_embedding,
            limit=limit,
            filters=filters,
        )
