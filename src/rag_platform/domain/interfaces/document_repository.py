"""Persistence port for ingested documents and their embeddings."""

from collections.abc import Mapping, Sequence
from typing import Protocol

from rag_platform.domain.entities.documents import IngestedDocument


class DocumentRepository(Protocol):
    """Store and retrieve documents with their chunk embeddings."""

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        """Return the stored document for a content hash, if it exists."""
        ...

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        """Persist a document, its chunks, and embeddings atomically.

        Return ``True`` when the document was stored and ``False`` when the
        content hash already exists; an existing document is never modified.
        """
        ...
