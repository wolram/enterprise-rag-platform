"""In-memory document repository for tests and local composition."""

from rag_platform.domain.entities.documents import IngestedDocument


class InMemoryDocumentRepository:
    """Content-addressed repository that keeps documents for one process.

    It implements the same ``DocumentRepository`` contract that the PostgreSQL
    adapter will satisfy, so ingestion idempotency can be verified before the
    database layer exists. Data is intentionally not persisted across restarts.
    """

    def __init__(self) -> None:
        self._documents: dict[str, IngestedDocument] = {}

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        """Return the stored document for a content hash, if it exists."""
        return self._documents.get(content_hash)

    def save(self, document: IngestedDocument) -> None:
        """Persist a document once per content hash."""
        self._documents.setdefault(document.content_hash, document)

    def __len__(self) -> int:
        return len(self._documents)
