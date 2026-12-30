"""Shared deterministic test doubles and helpers."""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.application.services import ApplicationServices
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import (
    DocumentFormat,
    LoadedDocument,
    LoadedPage,
)
from rag_platform.domain.entities.embeddings import Embedding
from rag_platform.domain.entities.search import SearchFilters, SearchResult
from rag_platform.domain.interfaces.document_loader import DocumentLoader
from rag_platform.domain.interfaces.embedding_provider import EmbeddingProvider
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository
from rag_platform.infrastructure.document_loaders import PdfDocumentLoader, TxtDocumentLoader


class DeterministicEmbeddingProvider:
    """Small deterministic embedder so tests never load a model."""

    dimension = 3

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> Embedding:
        return self._embed(text)

    def _embed(self, text: str) -> Embedding:
        digest = hashlib.sha256(text.encode()).digest()
        return tuple(1.0 + digest[index] / 255.0 for index in range(self.dimension))


class KeywordEmbeddingProvider:
    """Bag-of-keywords embedder with predictable cosine rankings."""

    dimension = 4
    keywords = ("alpha", "beta", "gamma", "delta")

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> Embedding:
        return self._embed(text)

    def _embed(self, text: str) -> Embedding:
        lowered = text.lower()
        counts = [float(lowered.count(keyword)) for keyword in self.keywords]
        norm = math.sqrt(sum(count * count for count in counts))
        if norm == 0.0:
            return (1.0, 0.0, 0.0, 0.0)
        return tuple(count / norm for count in counts)


@dataclass
class StubEmbeddingProvider:
    """Configurable EmbeddingProvider double that records calls."""

    dimension: int = 2
    query_embedding: Embedding = (1.0, 0.0)
    document_error: Exception | None = None
    query_error: Exception | None = None
    document_calls: list[list[str]] = field(default_factory=list)
    query_calls: list[str] = field(default_factory=list)

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        self.document_calls.append(list(texts))
        if self.document_error is not None:
            raise self.document_error
        return [
            tuple(
                1.0 if index == position % self.dimension else 0.0
                for index in range(self.dimension)
            )
            for position in range(len(texts))
        ]

    def embed_query(self, text: str) -> Embedding:
        self.query_calls.append(text)
        if self.query_error is not None:
            raise self.query_error
        return self.query_embedding


@dataclass
class RecordingLoader:
    """Configurable DocumentLoader double that records raw content calls."""

    pages: tuple[LoadedPage, ...] = field(
        default_factory=lambda: (LoadedPage(page=None, text="hello world"),)
    )
    document_format: DocumentFormat = DocumentFormat.TXT
    error: Exception | None = None
    calls: list[bytes] = field(default_factory=list)

    def load(self, content: bytes) -> LoadedDocument:
        self.calls.append(content)
        if self.error is not None:
            raise self.error
        return LoadedDocument(format=self.document_format, pages=self.pages)


class RecordingVectorStore:
    """VectorStore double that records search arguments or raises an error."""

    def __init__(
        self,
        *,
        results: list[SearchResult] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.results = results or []
        self.error = error
        self.calls: list[tuple[Embedding, int, SearchFilters | None]] = []

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        self.calls.append((tuple(query_embedding), limit, filters))
        if self.error is not None:
            raise self.error
        return self.results


def build_in_memory_services(
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 0,
    loaders: Mapping[DocumentFormat, DocumentLoader] | None = None,
    provider: EmbeddingProvider | None = None,
) -> tuple[ApplicationServices, InMemoryDocumentRepository]:
    """Build real application services with real loaders and an in-memory store."""
    resolved_provider: EmbeddingProvider = provider or DeterministicEmbeddingProvider()
    repository = InMemoryDocumentRepository(dimension=resolved_provider.dimension)
    resolved_loaders: Mapping[DocumentFormat, DocumentLoader] = (
        loaders
        if loaders is not None
        else {
            DocumentFormat.PDF: PdfDocumentLoader(),
            DocumentFormat.TXT: TxtDocumentLoader(),
        }
    )
    services = ApplicationServices(
        ingestion=IngestionService(
            loaders=resolved_loaders,
            repository=repository,
            chunking=ChunkingConfig(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            embedding_provider=resolved_provider,
        ),
        search=SearchService(embedding_provider=resolved_provider, vector_store=repository),
    )
    return services, repository
