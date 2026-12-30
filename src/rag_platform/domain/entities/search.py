"""Retrieval filters and scored search results."""

from dataclasses import dataclass

from rag_platform.domain.entities.documents import Chunk


@dataclass(frozen=True, slots=True)
class SearchFilters:
    """Optional metadata filters applied during similarity search."""

    filename: str | None = None
    document_id: str | None = None


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A retrieved chunk with its cosine similarity score."""

    chunk: Chunk
    score: float
