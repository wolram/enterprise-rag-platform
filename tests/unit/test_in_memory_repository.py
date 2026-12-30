"""Unit tests for the in-memory document repository adapter."""

from rag_platform.domain.entities.documents import DocumentFormat, IngestedDocument
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository


def _document(content_hash: str = "hash", filename: str = "notes.txt") -> IngestedDocument:
    return IngestedDocument(
        id="document-1",
        filename=filename,
        format=DocumentFormat.TXT,
        content_hash=content_hash,
        chunks=(),
    )


def test_missing_document_returns_none() -> None:
    repository = InMemoryDocumentRepository()

    assert repository.find_by_content_hash("missing") is None
    assert len(repository) == 0


def test_saved_document_is_returned_by_content_hash() -> None:
    repository = InMemoryDocumentRepository()
    document = _document()

    repository.save(document)

    assert repository.find_by_content_hash("hash") is document
    assert len(repository) == 1


def test_saving_same_content_hash_keeps_first_document() -> None:
    repository = InMemoryDocumentRepository()
    original = _document(filename="original.txt")
    duplicate = _document(filename="duplicate.txt")

    repository.save(original)
    repository.save(duplicate)

    assert repository.find_by_content_hash("hash") is original
    assert len(repository) == 1
