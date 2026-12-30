"""Unit tests for the in-memory document repository and vector store."""

import math

import pytest

from rag_platform.domain.entities.documents import Chunk, DocumentFormat, IngestedDocument
from rag_platform.domain.entities.embeddings import Embedding
from rag_platform.domain.entities.search import SearchFilters
from rag_platform.domain.exceptions import EmbeddingError
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository


def _chunk(
    chunk_id: str,
    *,
    document_id: str = "document-1",
    chunk_index: int = 0,
    filename: str = "notes.txt",
    content_hash: str = "hash",
    text: str = "text",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        text=text,
        page=None,
        filename=filename,
        content_hash=content_hash,
    )


def _document(
    content_hash: str = "hash",
    *,
    filename: str = "notes.txt",
    chunks: tuple[Chunk, ...] | None = None,
) -> IngestedDocument:
    resolved_chunks = (
        chunks if chunks is not None else (_chunk("chunk-1", content_hash=content_hash),)
    )
    return IngestedDocument(
        id="document-1",
        filename=filename,
        format=DocumentFormat.TXT,
        content_hash=content_hash,
        chunks=resolved_chunks,
    )


def test_missing_document_returns_none() -> None:
    repository = InMemoryDocumentRepository(dimension=3)

    assert repository.find_by_content_hash("missing") is None
    assert len(repository) == 0


def test_saved_document_is_returned_by_content_hash() -> None:
    repository = InMemoryDocumentRepository(dimension=3)
    document = _document()
    embeddings: dict[str, Embedding] = {"chunk-1": (1.0, 0.0, 0.0)}

    inserted = repository.save(document, embeddings)

    assert inserted is True
    assert repository.find_by_content_hash("hash") is document
    assert len(repository) == 1


def test_saving_same_content_hash_keeps_first_document() -> None:
    repository = InMemoryDocumentRepository(dimension=3)
    original = _document(filename="original.txt", chunks=(_chunk("chunk-1"),))
    duplicate = _document(filename="duplicate.txt", chunks=(_chunk("chunk-1"),))

    assert repository.save(original, {"chunk-1": (1.0, 0.0, 0.0)}) is True
    assert repository.save(duplicate, {"chunk-1": (0.0, 1.0, 0.0)}) is False

    assert repository.find_by_content_hash("hash") is original
    assert len(repository) == 1


def test_save_requires_exact_embedding_keys_and_dimensions() -> None:
    repository = InMemoryDocumentRepository(dimension=3)
    document = _document()

    with pytest.raises(EmbeddingError, match="must match document chunks"):
        repository.save(document, {})
    with pytest.raises(EmbeddingError, match="dimensions"):
        repository.save(document, {"chunk-1": (1.0, 0.0)})
    with pytest.raises(EmbeddingError, match="zero vector"):
        repository.save(document, {"chunk-1": (0.0, 0.0, 0.0)})

    assert len(repository) == 0


def test_invalid_repository_dimension_is_rejected() -> None:
    with pytest.raises(ValueError, match="dimension"):
        InMemoryDocumentRepository(dimension=0)


def test_search_orders_chunks_by_cosine_similarity() -> None:
    repository = InMemoryDocumentRepository(dimension=3)
    document = _document(
        "hash-1",
        filename="guide.pdf",
        chunks=(
            _chunk("chunk-same", chunk_index=0, filename="guide.pdf", content_hash="hash-1"),
            _chunk("chunk-orthogonal", chunk_index=1, filename="guide.pdf", content_hash="hash-1"),
            _chunk("chunk-opposite", chunk_index=2, filename="guide.pdf", content_hash="hash-1"),
        ),
    )
    repository.save(
        document,
        {
            "chunk-same": (1.0, 0.0, 0.0),
            "chunk-orthogonal": (0.0, 1.0, 0.0),
            "chunk-opposite": (-1.0, 0.0, 0.0),
        },
    )

    results = repository.search((1.0, 0.0, 0.0))

    assert [result.chunk.id for result in results] == [
        "chunk-same",
        "chunk-orthogonal",
        "chunk-opposite",
    ]
    assert math.isclose(results[0].score, 1.0)
    assert math.isclose(results[1].score, 0.0)
    assert math.isclose(results[2].score, -1.0)
    assert results[0].chunk.filename == "guide.pdf"


def test_search_respects_limit_and_tie_breaks_by_chunk_id() -> None:
    repository = InMemoryDocumentRepository(dimension=2)
    document = _document(
        "hash-1",
        chunks=(
            _chunk("chunk-b", chunk_index=0, content_hash="hash-1"),
            _chunk("chunk-a", chunk_index=1, content_hash="hash-1"),
        ),
    )
    repository.save(
        document,
        {"chunk-b": (1.0, 0.0), "chunk-a": (1.0, 0.0)},
    )

    results = repository.search((1.0, 0.0), limit=1)

    assert len(results) == 1
    assert results[0].chunk.id == "chunk-a"


def test_search_applies_filename_and_document_filters() -> None:
    repository = InMemoryDocumentRepository(dimension=2)
    first_document = IngestedDocument(
        id="document-1",
        filename="first.txt",
        format=DocumentFormat.TXT,
        content_hash="hash-1",
        chunks=(_chunk("chunk-1", content_hash="hash-1", filename="first.txt"),),
    )
    second_document = IngestedDocument(
        id="document-2",
        filename="second.txt",
        format=DocumentFormat.TXT,
        content_hash="hash-2",
        chunks=(
            _chunk(
                "chunk-2",
                document_id="document-2",
                content_hash="hash-2",
                filename="second.txt",
            ),
        ),
    )
    repository.save(first_document, {"chunk-1": (1.0, 0.0)})
    repository.save(second_document, {"chunk-2": (1.0, 0.0)})

    by_filename = repository.search((1.0, 0.0), filters=SearchFilters(filename="second.txt"))
    by_document = repository.search(
        (1.0, 0.0),
        filters=SearchFilters(document_id="document-1"),
    )
    both = repository.search(
        (1.0, 0.0),
        filters=SearchFilters(filename="second.txt", document_id="document-1"),
    )

    assert [result.chunk.id for result in by_filename] == ["chunk-2"]
    assert [result.chunk.id for result in by_document] == ["chunk-1"]
    assert both == []


def test_search_validates_limit_and_query_vector() -> None:
    repository = InMemoryDocumentRepository(dimension=3)

    with pytest.raises(ValueError, match="limit"):
        repository.search((1.0, 0.0, 0.0), limit=0)
    with pytest.raises(EmbeddingError, match="dimensions"):
        repository.search((1.0, 0.0))
    with pytest.raises(EmbeddingError, match="zero vector"):
        repository.search((0.0, 0.0, 0.0))
