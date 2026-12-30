"""Port for document parsing adapters."""

from typing import Protocol

from rag_platform.domain.entities.documents import LoadedDocument


class DocumentLoader(Protocol):
    """Extract text and page metadata from raw document bytes."""

    def load(self, content: bytes) -> LoadedDocument:
        """Parse a document or raise a domain ingestion error."""
        ...
