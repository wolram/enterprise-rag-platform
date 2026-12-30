"""Document entities and value objects used by the ingestion pipeline."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath
from typing import Self

from rag_platform.domain.exceptions import UnsupportedDocumentFormatError


class DocumentFormat(StrEnum):
    """Document formats supported by the ingestion pipeline."""

    PDF = "pdf"
    TXT = "txt"

    @classmethod
    def from_filename(cls, filename: str) -> Self:
        """Resolve a supported format from a filename extension."""
        suffix = PurePath(filename).suffix.lower()
        if suffix == ".pdf":
            return cls.PDF
        if suffix == ".txt":
            return cls.TXT
        supported = ", ".join(f".{document_format.value}" for document_format in cls)
        display_suffix = suffix or "<none>"
        raise UnsupportedDocumentFormatError(
            f"Unsupported document extension '{display_suffix}'. Supported: {supported}"
        )


@dataclass(frozen=True, slots=True)
class LoadedPage:
    """Text extracted from one page, or the whole file when pagination is absent."""

    page: int | None
    text: str


@dataclass(frozen=True, slots=True)
class LoadedDocument:
    """Raw loaded content before normalisation and chunking."""

    format: DocumentFormat
    pages: tuple[LoadedPage, ...]


@dataclass(frozen=True, slots=True)
class Chunk:
    """A traceable, embeddable piece of a document."""

    id: str
    document_id: str
    chunk_index: int
    text: str
    page: int | None
    filename: str
    content_hash: str


@dataclass(frozen=True, slots=True)
class IngestedDocument:
    """A normalised and chunked document ready for persistence and embedding."""

    id: str
    filename: str
    format: DocumentFormat
    content_hash: str
    chunks: tuple[Chunk, ...]
