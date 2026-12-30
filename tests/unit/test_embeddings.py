"""Unit tests for embedding validation value rules."""

from collections.abc import Sequence
from typing import cast

import pytest

from rag_platform.domain.entities.documents import Chunk, DocumentFormat, IngestedDocument
from rag_platform.domain.entities.embeddings import (
    validate_document_embeddings,
    validate_embedding,
)
from rag_platform.domain.exceptions import EmbeddingError


def _chunk(chunk_id: str, chunk_index: int) -> Chunk:
    return Chunk(
        id=chunk_id,
        document_id="document-1",
        chunk_index=chunk_index,
        text="text",
        page=None,
        filename="notes.txt",
        content_hash="hash",
    )


def _document() -> IngestedDocument:
    return IngestedDocument(
        id="document-1",
        filename="notes.txt",
        format=DocumentFormat.TXT,
        content_hash="hash",
        chunks=(_chunk("chunk-1", 0), _chunk("chunk-2", 1)),
    )


def test_validate_embedding_returns_immutable_float_tuple() -> None:
    embedding = validate_embedding((1, 2.5, -3), expected_dimension=3)

    assert embedding == (1.0, 2.5, -3.0)
    assert all(isinstance(value, float) for value in embedding)


def test_validate_embedding_rejects_wrong_dimension() -> None:
    with pytest.raises(EmbeddingError, match="dimensions"):
        validate_embedding((1.0, 0.0), expected_dimension=3)


def test_validate_embedding_rejects_non_numeric_values() -> None:
    values = cast("Sequence[float]", ["not-a-number", 1.0])

    with pytest.raises(EmbeddingError, match="numeric"):
        validate_embedding(values, expected_dimension=2)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ((float("nan"), 1.0), "non-finite"),
        ((float("inf"), 1.0), "non-finite"),
        ((0.0, 0.0), "zero vector"),
    ],
)
def test_validate_embedding_rejects_invalid_values(
    values: tuple[float, ...],
    message: str,
) -> None:
    with pytest.raises(EmbeddingError, match=message):
        validate_embedding(values, expected_dimension=2)


def test_validate_document_embeddings_returns_vectors_in_chunk_order() -> None:
    document = _document()

    validated = validate_document_embeddings(
        document,
        {
            "chunk-2": (0.0, 1.0),
            "chunk-1": (1.0, 0.0),
        },
        expected_dimension=2,
    )

    assert list(validated) == ["chunk-1", "chunk-2"]
    assert validated["chunk-1"] == (1.0, 0.0)
    assert validated["chunk-2"] == (0.0, 1.0)


def test_validate_document_embeddings_rejects_missing_or_extra_keys() -> None:
    document = _document()

    with pytest.raises(EmbeddingError, match="match document chunks"):
        validate_document_embeddings(document, {"chunk-1": (1.0, 0.0)}, expected_dimension=2)
    with pytest.raises(EmbeddingError, match="match document chunks"):
        validate_document_embeddings(
            document,
            {
                "chunk-1": (1.0, 0.0),
                "chunk-2": (0.0, 1.0),
                "extra": (1.0, 0.0),
            },
            expected_dimension=2,
        )
