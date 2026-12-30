"""Unit tests for document formats and chunking configuration."""

import pytest

from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import DocumentFormat
from rag_platform.domain.exceptions import UnsupportedDocumentFormatError


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("report.pdf", DocumentFormat.PDF),
        ("REPORT.PDF", DocumentFormat.PDF),
        ("notes.txt", DocumentFormat.TXT),
        ("archive/2026/notes.TxT", DocumentFormat.TXT),
        ("windows\\path\\report.pdf", DocumentFormat.PDF),
    ],
)
def test_format_is_resolved_from_extension(
    filename: str,
    expected: DocumentFormat,
) -> None:
    assert DocumentFormat.from_filename(filename) == expected


@pytest.mark.parametrize("filename", ["report.docx", "report", "report.pdf.txt.zip"])
def test_unsupported_extensions_are_rejected(filename: str) -> None:
    with pytest.raises(UnsupportedDocumentFormatError, match="Unsupported document extension"):
        DocumentFormat.from_filename(filename)


def test_missing_extension_is_reported_in_error() -> None:
    with pytest.raises(UnsupportedDocumentFormatError, match=r"<none>"):
        DocumentFormat.from_filename("report")


def test_chunking_config_has_local_defaults() -> None:
    config = ChunkingConfig()

    assert config.chunk_size == 800
    assert config.chunk_overlap == 120


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "message"),
    [
        (0, 0, "chunk_size must be greater than zero"),
        (-10, 0, "chunk_size must be greater than zero"),
        (100, -1, "chunk_overlap must be zero or greater"),
        (100, 100, "chunk_overlap must be smaller than chunk_size"),
        (100, 150, "chunk_overlap must be smaller than chunk_size"),
    ],
)
def test_invalid_chunking_config_is_rejected(
    chunk_size: int,
    chunk_overlap: int,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
