"""Unit tests for the ingestion use case with fake ports."""

import hashlib
from collections.abc import Mapping, Sequence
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
from rag_platform.domain.entities.embeddings import Embedding
from rag_platform.domain.exceptions import (
    DocumentParseError,
    EmbeddingError,
    EmptyDocumentError,
    IngestionError,
    InvalidDocumentError,
    UnsupportedDocumentFormatError,
)
from rag_platform.domain.interfaces.document_loader import DocumentLoader


@dataclass
class FakeEmbeddingProvider:
    """Deterministic EmbeddingProvider that records calls."""

    dimension: int = 3
    returned_embeddings: list[Embedding] | None = None
    document_calls: list[list[str]] = field(default_factory=list)
    query_calls: list[str] = field(default_factory=list)

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        self.document_calls.append(list(texts))
        if self.returned_embeddings is not None:
            return self.returned_embeddings
        return [self._vector(position) for position in range(len(texts))]

    def embed_query(self, text: str) -> Embedding:
        self.query_calls.append(text)
        return self._vector(0)

    def _vector(self, position: int) -> Embedding:
        return tuple(
            1.0 if index == position % self.dimension else 0.0 for index in range(self.dimension)
        )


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
    """In-memory DocumentRepository that records saves and embeddings."""

    def __init__(self) -> None:
        self._documents: dict[str, IngestedDocument] = {}
        self.save_calls: list[IngestedDocument] = []
        self.saved_embeddings: list[dict[str, Embedding]] = []

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        return self._documents.get(content_hash)

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        self.save_calls.append(document)
        self.saved_embeddings.append(
            {chunk_id: tuple(values) for chunk_id, values in embeddings.items()}
        )
        if document.content_hash in self._documents:
            return False
        self._documents[document.content_hash] = document
        return True


class RacingRepository(FakeRepository):
    """Repository whose first lookup misses, then reports a duplicate on save."""

    def __init__(self) -> None:
        super().__init__()
        self._lookups = 0
        self._stored: IngestedDocument | None = None

    def find_by_content_hash(self, content_hash: str) -> IngestedDocument | None:
        self._lookups += 1
        if self._lookups == 1:
            return None
        return self._stored

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        self.save_calls.append(document)
        self._stored = document
        return False


class LostWriteRepository(FakeRepository):
    """Repository that reports a duplicate but returns no stored document."""

    def save(
        self,
        document: IngestedDocument,
        embeddings: Mapping[str, Sequence[float]],
    ) -> bool:
        self.save_calls.append(document)
        return False


def _service(
    loader: DocumentLoader,
    repository: FakeRepository,
    *,
    embedding_provider: FakeEmbeddingProvider | None = None,
    chunk_size: int = 200,
    chunk_overlap: int = 20,
) -> IngestionService:
    return IngestionService(
        loaders={DocumentFormat.TXT: loader, DocumentFormat.PDF: loader},
        repository=repository,
        chunking=ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
        embedding_provider=embedding_provider or FakeEmbeddingProvider(),
    )


def test_ingest_builds_traceable_chunks_with_metadata() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="  Hello   world.\r\nSecond line. "),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider()
    service = _service(loader, repository, embedding_provider=provider)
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


def test_ingest_embeds_chunk_texts_and_persists_matching_vectors() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=1, text="alpha beta gamma delta epsilon"),),
        document_format=DocumentFormat.PDF,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider()
    service = _service(
        loader,
        repository,
        embedding_provider=provider,
        chunk_size=12,
        chunk_overlap=0,
    )

    document = service.ingest(filename="report.pdf", content=b"%PDF").document

    assert len(document.chunks) > 1
    expected_texts = [chunk.text for chunk in document.chunks]
    assert provider.document_calls == [expected_texts]
    assert provider.query_calls == []
    saved = repository.saved_embeddings[0]
    assert set(saved) == {chunk.id for chunk in document.chunks}
    assert all(len(embedding) == provider.dimension for embedding in saved.values())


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


def test_reingesting_same_content_is_idempotent_without_reembedding() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="same content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider()
    service = _service(loader, repository, embedding_provider=provider)
    content = b"same content bytes"

    first = service.ingest(filename="first.txt", content=content)
    second = service.ingest(filename="renamed/copy.txt", content=content)

    assert first.already_existed is False
    assert second.already_existed is True
    assert second.document is first.document
    assert second.document.filename == "first.txt"
    assert len(loader.calls) == 1
    assert len(provider.document_calls) == 1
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
        embedding_provider=FakeEmbeddingProvider(),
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


def test_document_without_extractable_text_is_rejected_before_embedding() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=1, text=" \n\t \x00"), LoadedPage(page=2, text="")),
        document_format=DocumentFormat.PDF,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider()
    service = _service(loader, repository, embedding_provider=provider)

    with pytest.raises(EmptyDocumentError):
        service.ingest(filename="blank.pdf", content=b"blank")

    assert provider.document_calls == []
    assert repository.save_calls == []


def test_wrong_embedding_count_is_rejected_without_saving() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider(returned_embeddings=[])
    service = _service(loader, repository, embedding_provider=provider)

    with pytest.raises(EmbeddingError, match="returned 0 embeddings"):
        service.ingest(filename="notes.txt", content=b"content")

    assert repository.save_calls == []


def test_wrong_embedding_dimension_is_rejected_without_saving() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider(returned_embeddings=[(1.0, 0.0)])
    service = _service(loader, repository, embedding_provider=provider)

    with pytest.raises(EmbeddingError, match="dimensions"):
        service.ingest(filename="notes.txt", content=b"content")

    assert repository.save_calls == []


def test_zero_embedding_vector_is_rejected_without_saving() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = FakeRepository()
    provider = FakeEmbeddingProvider(returned_embeddings=[(0.0, 0.0, 0.0)])
    service = _service(loader, repository, embedding_provider=provider)

    with pytest.raises(EmbeddingError, match="zero vector"):
        service.ingest(filename="notes.txt", content=b"content")

    assert repository.save_calls == []


def test_concurrent_duplicate_returns_existing_document() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = RacingRepository()
    service = _service(loader, repository)

    result = service.ingest(filename="notes.txt", content=b"content")

    assert result.already_existed is True
    assert result.document.id
    assert len(repository.save_calls) == 1


def test_duplicate_save_without_stored_document_raises() -> None:
    loader = FakeLoader(
        pages=(LoadedPage(page=None, text="content"),),
        document_format=DocumentFormat.TXT,
    )
    repository = LostWriteRepository()
    service = _service(loader, repository)

    with pytest.raises(IngestionError, match="duplicate content"):
        service.ingest(filename="notes.txt", content=b"content")
