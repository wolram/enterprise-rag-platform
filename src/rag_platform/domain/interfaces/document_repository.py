"""Persistence port for ingested documents."""

from typing import Protocol

from rag_platform.domain.entities.documents import IngestedDocument


class DocumentRepository(Protocol):
    """Store and retrieve ingested documents by content hash."""

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        """Return the stored document for a content hash, if it exists."""
        ...

    def save(self, document: IngestedDocument) -> None:
        """Persist a document without duplicating an existing content hash."""
        ...
