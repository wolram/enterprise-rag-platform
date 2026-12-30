"""Port for embedding providers."""

from collections.abc import Sequence
from typing import Protocol

from rag_platform.domain.entities.embeddings import Embedding


class EmbeddingProvider(Protocol):
    """Convert document chunks and queries into comparable embedding vectors."""

    @property
    def dimension(self) -> int:
        """Return the fixed vector dimension produced by this provider."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        """Embed document texts in order, preserving input order."""
        ...

    def embed_query(self, text: str) -> Embedding:
        """Embed a single search query."""
        ...
