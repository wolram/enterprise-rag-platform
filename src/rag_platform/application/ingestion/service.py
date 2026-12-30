"""Ingestion use case: load, normalise, chunk, and persist documents."""

import hashlib
import uuid
from collections.abc import Mapping
from dataclasses import dataclass

from rag_platform.application.ingestion.chunker import split_text
from rag_platform.application.ingestion.normalizer import normalize_text
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import (
    Chunk,
    DocumentFormat,
    IngestedDocument,
    LoadedPage,
)
from rag_platform.domain.entities.embeddings import validate_document_embeddings
from rag_platform.domain.exceptions import (
    EmbeddingError,
    EmptyDocumentError,
    IngestionError,
    InvalidDocumentError,
    UnsupportedDocumentFormatError,
)
from rag_platform.domain.interfaces.document_loader import DocumentLoader
from rag_platform.domain.interfaces.document_repository import DocumentRepository
from rag_platform.domain.interfaces.embedding_provider import EmbeddingProvider

_ID_NAMESPACE = uuid.uuid5(
    uuid.NAMESPACE_URL,
    "https://github.com/wolram/enterprise-rag-platform",
)


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Outcome of an ingestion request."""

    document: IngestedDocument
    already_existed: bool


class IngestionService:
    """Orchestrate idempotent ingestion through domain ports."""

    def __init__(
        self,
        *,
        loaders: Mapping[DocumentFormat, DocumentLoader],
        repository: DocumentRepository,
        chunking: ChunkingConfig,
        embedding_provider: EmbeddingProvider,
        id_namespace: uuid.UUID = _ID_NAMESPACE,
    ) -> None:
        self._loaders = dict(loaders)
        self._repository = repository
        self._chunking = chunking
        self._embedding_provider = embedding_provider
        self._id_namespace = id_namespace

    def ingest(self, *, filename: str, content: bytes) -> IngestionResult:
        """Ingest a document exactly once per content hash.

        Reprocessing the same bytes returns the stored document with
        ``already_existed=True`` and never creates duplicate chunks.
        """
        safe_filename = _sanitize_filename(filename)
        document_format = DocumentFormat.from_filename(safe_filename)
        content_hash = hashlib.sha256(content).hexdigest()

        existing = self._repository.find_by_content_hash(content_hash)
        if existing is not None:
            return IngestionResult(document=existing, already_existed=True)

        loader = self._loaders.get(document_format)
        if loader is None:
            raise UnsupportedDocumentFormatError(
                f"No loader registered for format '{document_format.value}'"
            )

        loaded = loader.load(content)
        document_id = str(uuid.uuid5(self._id_namespace, f"document:{content_hash}"))
        chunks = _build_chunks(
            loaded.pages,
            document_id=document_id,
            filename=safe_filename,
            content_hash=content_hash,
            chunking=self._chunking,
            id_namespace=self._id_namespace,
        )
        if not chunks:
            raise EmptyDocumentError("Document contains no extractable text")

        document = IngestedDocument(
            id=document_id,
            filename=safe_filename,
            format=document_format,
            content_hash=content_hash,
            chunks=tuple(chunks),
        )
        raw_embeddings = self._embedding_provider.embed_documents(
            [chunk.text for chunk in document.chunks]
        )
        if len(raw_embeddings) != len(document.chunks):
            raise EmbeddingError(
                f"Embedding provider returned {len(raw_embeddings)} embeddings "
                f"for {len(document.chunks)} chunks"
            )
        embeddings = validate_document_embeddings(
            document,
            {
                chunk.id: embedding
                for chunk, embedding in zip(
                    document.chunks,
                    raw_embeddings,
                    strict=True,
                )
            },
            expected_dimension=self._embedding_provider.dimension,
        )

        inserted = self._repository.save(document, embeddings)
        if not inserted:
            existing = self._repository.find_by_content_hash(content_hash)
            if existing is not None:
                return IngestionResult(document=existing, already_existed=True)
            raise IngestionError(
                "Repository reported duplicate content but no stored document was found"
            )
        return IngestionResult(document=document, already_existed=False)


def _sanitize_filename(filename: str) -> str:
    """Keep only the base filename and reject empty or control-character input."""
    name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not name or name in {".", ".."}:
        raise InvalidDocumentError("A non-empty filename is required")
    if any(ord(character) < 32 or ord(character) == 127 for character in name):
        raise InvalidDocumentError("Filename contains control characters")
    return name


def _build_chunks(
    pages: tuple[LoadedPage, ...],
    *,
    document_id: str,
    filename: str,
    content_hash: str,
    chunking: ChunkingConfig,
    id_namespace: uuid.UUID,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for loaded_page in pages:
        page_text = normalize_text(loaded_page.text)
        for chunk_text in split_text(page_text, chunking):
            chunk_index = len(chunks)
            chunk_id = str(
                uuid.uuid5(
                    id_namespace,
                    f"chunk:{document_id}:{chunk_index}",
                )
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document_id,
                    chunk_index=chunk_index,
                    text=chunk_text,
                    page=loaded_page.page,
                    filename=filename,
                    content_hash=content_hash,
                )
            )
    return chunks
