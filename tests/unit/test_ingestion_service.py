"""Unit tests for the ingestion use case with fake ports."""

import hashlib
from dataclasses import dataclass, field

import pytest

from rag_platform.application.ingestion.service import IngestionResult, IngestionService
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import (
    DocumentFormat,
    IngestedDocument,
    LoadedDocument,
    LoadedPage,
)
from rag_platform.domain.exceptions import (
    DocumentParseError,
    EmptyDocumentError,
    InvalidDocumentError,
    UnsupportedDocumentFormatError,
)
from rag_platform.domain.interfaces.document_loader import DocumentLoader


@dataclass
class FakeLoader:
    """In-memory DocumentLoader that records calls."""

    pages: tuple[LoadedPage, ...]
    document_format: DocumentFormat
    error: Exception | None = None
    calls: list[bytes] = field(default_factory=list)

    def load(self, content: bytes) -> LoadedDocument:
        self.calls.append(content)
        if self.error is not None:
            raise self.error
        return LoadedDocument(format=self.document_format, pages=self.pages)


class FakeRepository:
    """In-memory DocumentRepository that records saves."""

    def __init__(self) -> None:
        self._documents: dict[str, IngestedDocument] = {}
        self.save_calls: list[IngestedDocument] = []

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        return self._documents.get(content_hash)

    def save(self, document: IngestedDocument) -> None:
        self.save_calls.append(document)
        self._documents.setdefault(document.content_hash, document)


def _service(
    loader: DocumentLoader,
    repository: FakeRepository,
    *,
    chunk_size: int = 200,
    chunk_overlap: int = 20,
) -> IngestionService:
    return IngestionService(
        loaders={DocumentFormat.TXT: loader, DocumentFormat.PDF: loader},
        repository=repository,
        chunking=ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
    )


def test_ingest_builds_traceable_chunks_with_metadata() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="  Hello   world.\r\nSecond line. "),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    service = _service(loader, repository)
    content = b"  Hello   world.\r\nSecond line. "

    result = service.ingest(filename="docs/notes.txt", content=content)

    assert isinstance(result, IngestionResult)
    assert result.already_existed is False
    assert loader.calls == [content]
    assert len(repository.save_calls) == 1
    document = result.document
    assert repository.save_calls[0] is document
    assert document.filename == "notes.txt"
    assert document.format == DocumentFormat.TXT
    assert document.content_hash == hashlib.sha256(content).hexdigest()
    assert document.id
    assert len(document.chunks) == 1
    chunk = document.chunks[0]
    assert chunk.document_id == document.id
    assert chunk.filename == "notes.txt"
    assert chunk.page is None
    assert chunk.chunk_index == 0
    assert chunk.text == "Hello world.\nSecond line."
    assert chunk.content_hash == document.content_hash
    assert chunk.id


def test_content_hash_is_sha256_of_raw_bytes() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="same text"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    service = _service(loader, repository)
    content = b"raw bytes \xff"

    result = service.ingest(filename="notes.txt", content=content)

    assert result.document.content_hash == hashlib.sha256(content).hexdigest()


def test_ingest_assigns_global_chunk_indexes_and_preserves_pages() -> None:
    loader = FakeLoader(
        pages=(
            LoadedPage(page=1, text="alpha beta gamma delta"),
            LoadedPage(page=2, text="   "),
            LoadedPage(page=3, text="epsilon zeta eta theta"),
        ),
        document_format=DocumentFormat.PDF,
    )
    repository = FakeRepository()
    service = _service(loader, repository, chunk_size=18, chunk_overlap=0)

    document = service.ingest(filename="report.pdf", content=b"%PDF").document

    assert [(chunk.chunk_index, chunk.page) for chunk in document.chunks] == [
        (0, 1),
        (1, 1),
        (2, 3),
        (3, 3),
    ]
    assert all(chunk.document_id == document.id for chunk in document.chunks)
    assert all(chunk.content_hash == document.content_hash for chunk in document.chunks)
    assert all(chunk.filename == "report.pdf" for chunk in document.chunks)
    assert len({chunk.id for chunk in document.chunks}) == len(document.chunks)


def test_document_and_chunk_ids_are_deterministic() -> None:
    content = b"deterministic input"
    first_loader = FakeLoader(
        pages=(LoadedPage(page=None, text="some text for chunking"),),
        document_format=DocumentFormat.TXT,
    )
    second_loader = FakeLoader(
        pages=(LoadedPage(page=None, text="some text for chunking"),),
        document_format=DocumentFormat.TXT,
    )

    first = _service(first_loader, FakeRepository()).ingest(filename="a.txt", content=content)
    second = _service(second_loader, FakeRepository()).ingest(filename="a.txt", content=content)

    assert first.document.id == second.document.id
    assert [chunk.id for chunk in first.document.chunks] == [
        chunk.id for chunk in second.document.chunks
    ]


def test_reingesting_same_content_is_idempotent() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="same content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    service = _service(loader, repository)
    content = b"same content bytes"

    first = service.ingest(filename="first.txt", content=content)
    second = service.ingest(filename="renamed/copy.txt", content=content)

    assert first.already_existed is False
    assert second.already_existed is True
    assert second.document is first.document
    assert second.document.filename == "first.txt"
    assert len(loader.calls) == 1
    assert len(repository.save_calls) == 1


def test_different_content_creates_separate_documents() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    service = _service(loader, repository)

    first = service.ingest(filename="one.txt", content=b"one")
    second = service.ingest(filename="two.txt", content=b"two")

    assert first.already_existed is False
    assert second.already_existed is False
    assert first.document.id != second.document.id
    assert len(repository.save_calls) == 2


def test_chunking_configuration_controls_chunk_count() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="one two three four five six seven eight"),),
        document_format=DocumentFormat.TXT,
    )
    service = _service(loader, FakeRepository(), chunk_size=16, chunk_overlap=0)

    document = service.ingest(filename="words.txt", content=b"words").document

    assert len(document.chunks) > 1
    assert all(len(chunk.text) <= 16 for chunk in document.chunks)


@pytest.mark.parametrize(
    "filename",
    ["", "   ", ".", "..", "bad\nname.txt", "bad\x00name.txt", "bad\x7fname.txt"],
)
def test_invalid_filenames_are_rejected(filename: str) -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    service = _service(loader, repository)

    with pytest.raises(InvalidDocumentError):
        service.ingest(filename=filename, content=b"content")

    assert loader.calls == []
    assert repository.save_calls == []


def test_windows_paths_are_reduced_to_base_filename() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    service = _service(loader, FakeRepository())

    document = service.ingest(filename=r"C:\Users\demo\notes.txt", content=b"content").document

    assert document.filename == "notes.txt"


def test_unsupported_format_is_rejected_before_loading() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    service = _service(loader, repository)

    with pytest.raises(UnsupportedDocumentFormatError, match="Unsupported document extension"):
        service.ingest(filename="archive.zip", content=b"content")

    assert loader.calls == []
    assert repository.save_calls == []


def test_missing_loader_for_supported_format_is_rejected() -> None:
    repository = FakeRepository()
    service = IngestionService(
        loaders={},
        repository=repository,
        chunking=ChunkingConfig(),
    )

    with pytest.raises(UnsupportedDocumentFormatError, match="No loader registered"):
        service.ingest(filename="notes.txt", content=b"content")

    assert repository.save_calls == []


def test_parse_errors_from_loader_propagate_without_saving() -> None:
    loader = FakeLoader(
        pages=(),
        document_format=DocumentFormat.PDF,
        error=DocumentParseError("broken pdf"),
    )
    repository = FakeRepository()
    service = _service(loader, repository)

    with pytest.raises(DocumentParseError, match="broken pdf"):
        service.ingest(filename="broken.pdf", content=b"broken")

    assert repository.save_calls == []


def test_document_without_extractable_text_is_rejected() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=1, text=" \n\t \x00"), LoadedPage(page=2, text="")),
        document_format=DocumentFormat.PDF,
    )
    repository = FakeRepository()
    service = _service(loader, repository)

    with pytest.raises(EmptyDocumentError):
        service.ingest(filename="blank.pdf", content=b"blank")

    assert repository.save_calls == []
