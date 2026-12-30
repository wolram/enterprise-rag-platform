"""Integration tests for the ingestion pipeline with real loader adapters."""

import hashlib
from collections.abc import Sequence

import pymupdf

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import DocumentFormat
from rag_platform.domain.entities.embeddings import Embedding
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository
from rag_platform.infrastructure.document_loaders import PdfDocumentLoader, TxtDocumentLoader


class DeterministicEmbeddingProvider:
    """Small deterministic embedder so integration tests never load a model."""

    dimension = 3

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> Embedding:
        return self._embed(text)

    def _embed(self, text: str) -> Embedding:
        digest = hashlib.sha256(text.encode()).digest()
        return tuple(1.0 + digest[index] / 255.0 for index in range(self.dimension))


def _service() -> tuple[IngestionService, InMemoryDocumentRepository]:
    provider = DeterministicEmbeddingProvider()
    repository = InMemoryDocumentRepository(dimension=provider.dimension)
    service = IngestionService(
        loaders={
            DocumentFormat.PDF: PdfDocumentLoader(),
            DocumentFormat.TXT: TxtDocumentLoader(),
        },
        repository=repository,
        chunking=ChunkingConfig(chunk_size=40, chunk_overlap=8),
        embedding_provider=provider,
    )
    return service, repository


def test_pdf_pipeline_preserves_pages_metadata_and_idempotency() -> None:
    document = pymupdf.open()  # type: ignore[no-untyped-call]
    try:
        first_page = document.new_page()
        first_page.insert_text((72, 72), "First page contains enough words to chunk.")
        document.new_page()
        third_page = document.new_page()
        third_page.insert_text((72, 72), "Third page content appears here.")
        pdf_content = bytes(document.tobytes())  # type: ignore[no-untyped-call]
    finally:
        document.close()  # type: ignore[no-untyped-call]

    service, repository = _service()
    first = service.ingest(filename="report.pdf", content=pdf_content)
    second = service.ingest(filename="copy/report.pdf", content=pdf_content)

    assert first.already_existed is False
    assert second.already_existed is True
    assert second.document is first.document
    assert len(repository) == 1
    assert first.document.format == DocumentFormat.PDF
    assert first.document.content_hash == hashlib.sha256(pdf_content).hexdigest()
    assert len(first.document.chunks) > 1

    pages = {chunk.page for chunk in first.document.chunks}
    assert pages == {1, 3}
    assert [chunk.chunk_index for chunk in first.document.chunks] == list(
        range(len(first.document.chunks))
    )
    assert all(chunk.document_id == first.document.id for chunk in first.document.chunks)
    assert all(chunk.filename == "report.pdf" for chunk in first.document.chunks)
    assert all(chunk.content_hash == first.document.content_hash for chunk in first.document.chunks)
    assert all(len(chunk.text) <= 40 for chunk in first.document.chunks)


def test_txt_pipeline_normalises_windows_encoded_content() -> None:
    service, repository = _service()
    content = "Ação   e café\r\n\r\n\r\nlinha   final".encode("cp1252")

    result = service.ingest(filename="notes.txt", content=content)

    document = result.document
    assert result.already_existed is False
    assert len(repository) == 1
    assert document.format == DocumentFormat.TXT
    assert document.chunks
    combined_text = " ".join(chunk.text for chunk in document.chunks)
    assert "Ação e café" in combined_text
    assert all(chunk.page is None for chunk in document.chunks)
    assert all("\r" not in chunk.text for chunk in document.chunks)
