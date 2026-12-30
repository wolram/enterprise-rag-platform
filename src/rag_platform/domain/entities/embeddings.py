"""Embedding value objects and validation rules."""

import math
from collections.abc import Mapping, Sequence

from rag_platform.domain.entities.documents import IngestedDocument
from rag_platform.domain.exceptions import EmbeddingError

type Embedding = tuple[float, ...]


def validate_embedding(values: Sequence[float], *, expected_dimension: int) -> Embedding:
    """Validate a vector's shape and values, returning an immutable embedding."""
    if len(values) != expected_dimension:
        raise EmbeddingError(
            f"Expected embedding with {expected_dimension} dimensions, got {len(values)}"
        )

    try:
        embedding = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise EmbeddingError("Embedding values must be numeric") from exc

    if not all(math.isfinite(value) for value in embedding):
        raise EmbeddingError("Embedding contains non-finite values")
    if not any(value != 0.0 for value in embedding):
        raise EmbeddingError("Embedding must not be a zero vector")
    return embedding


def validate_document_embeddings(
    document: IngestedDocument,
    embeddings: Mapping[str, Sequence[float]],
    *,
    expected_dimension: int,
) -> dict[str, Embedding]:
    """Validate embeddings keyed by chunk ID against a document's chunks."""
    chunk_ids = [chunk.id for chunk in document.chunks]
    if set(embeddings) != set(chunk_ids):
        raise EmbeddingError("Embeddings must match document chunks exactly")
    return {
        chunk_id: validate_embedding(
            embeddings[chunk_id],
            expected_dimension=expected_dimension,
        )
        for chunk_id in chunk_ids
    }
