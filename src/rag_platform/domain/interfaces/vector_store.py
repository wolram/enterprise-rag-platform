"""Port for similarity search over stored chunk embeddings."""

from collections.abc import Sequence
from typing import Protocol

from rag_platform.domain.entities.search import SearchFilters, SearchResult


class VectorStore(Protocol):
    """Retrieve the most similar chunks using cosine similarity."""

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        """Return up to ``limit`` chunks ordered by descending similarity."""
        ...
