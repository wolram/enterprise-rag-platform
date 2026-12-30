"""Unit tests for the retrieval use case and in-memory pipeline."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import pytest

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import (
    Chunk,
    DocumentFormat,
    LoadedDocument,
    LoadedPage,
)
from rag_platform.domain.entities.embeddings import Embedding
from rag_platform.domain.entities.search import SearchFilters, SearchResult
from rag_platform.domain.exceptions import EmbeddingError, InvalidQueryError
from rag_platform.infrastructure.database.in_memory import InMemoryDocumentRepository


@dataclass
class StubEmbeddingProvider:
    dimension: int = 3
    query_embedding: tuple[float, ...] = (1.0, 0.0, 0.0)
    query_calls: list[str] = field(default_factory=list)

    def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
        return [
            tuple(
                1.0 if index == position % self.dimension else 0.0
                for index in range(self.dimension)
            )
            for position in range(len(texts))
        ]

    def embed_query(self, text: str) -> Embedding:
        self.query_calls.append(text)
        return self.query_embedding


class RecordingVectorStore:
    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.results = results or []
        self.calls: list[tuple[Embedding, int, SearchFilters | None]] = []

    def search(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 5,
        filters: SearchFilters | None = None,
    ) -> list[SearchResult]:
        self.calls.append((tuple(query_embedding), limit, filters))
        return self.results


def _chunk() -> Chunk:
    return Chunk(
        id="chunk-1",
        document_id="document-1",
        chunk_index=0,
        text="text",
        page=1,
        filename="notes.txt",
        content_hash="hash",
    )


def test_search_strips_query_and_forwards_embedding_limit_and_filters() -> None:
    provider = StubEmbeddingProvider()
    expected = [SearchResult(chunk=_chunk(), score=0.9)]
    store = RecordingVectorStore(expected)
    service = SearchService(embedding_provider=provider, vector_store=store)
    filters = SearchFilters(filename="notes.txt")

    results = service.search("  hello world  ", limit=3, filters=filters)

    assert results == expected
    assert provider.query_calls == ["hello world"]
    assert store.calls == [((1.0, 0.0, 0.0), 3, filters)]


@pytest.mark.parametrize("query", ["", "   ", "\n"])
def test_search_rejects_empty_query_without_embedding(query: str) -> None:
    provider = StubEmbeddingProvider()
    store = RecordingVectorStore()
    service = SearchService(embedding_provider=provider, vector_store=store)

    with pytest.raises(InvalidQueryError, match="Query must not be empty"):
        service.search(query)

    assert provider.query_calls == []
    assert store.calls == []


def test_search_rejects_non_positive_limit_without_embedding() -> None:
    provider = StubEmbeddingProvider()
    store = RecordingVectorStore()
    service = SearchService(embedding_provider=provider, vector_store=store)

    with pytest.raises(InvalidQueryError, match="limit"):
        service.search("hello", limit=0)

    assert provider.query_calls == []
    assert store.calls == []


def test_search_rejects_invalid_query_embedding() -> None:
    provider = StubEmbeddingProvider(query_embedding=(1.0, 0.0))
    store = RecordingVectorStore()
    service = SearchService(embedding_provider=provider, vector_store=store)

    with pytest.raises(EmbeddingError, match="dimensions"):
        service.search("hello")

    assert store.calls == []


def test_ingestion_and_search_work_together_with_in_memory_adapters() -> None:
    @dataclass
    class ContentLoader:
        def load(self, content: bytes) -> LoadedDocument:
            return LoadedDocument(
                format=DocumentFormat.TXT,
                pages=(LoadedPage(page=None, text=content.decode()),),
            )

    class KeywordEmbeddingProvider:
        dimension = 3

        def embed_documents(self, texts: Sequence[str]) -> list[Embedding]:
            return [self._embed(text) for text in texts]

        def embed_query(self, text: str) -> Embedding:
            return self._embed(text)

        def _embed(self, text: str) -> Embedding:
            lowered = text.lower()
            return (
                1.0 if "cat" in lowered else 0.0,
                1.0 if "dog" in lowered else 0.0,
                0.5,
            )

    provider = KeywordEmbeddingProvider()
    repository = InMemoryDocumentRepository(dimension=3)
    ingestion = IngestionService(
        loaders={DocumentFormat.TXT: ContentLoader()},
        repository=repository,
        chunking=ChunkingConfig(chunk_size=200, chunk_overlap=0),
        embedding_provider=provider,
    )
    ingestion.ingest(filename="cats.txt", content=b"cat facts")
    ingestion.ingest(filename="dogs.txt", content=b"dog facts")

    service = SearchService(embedding_provider=provider, vector_store=repository)
    results = service.search("cat", filters=SearchFilters(filename="cats.txt"))

    assert len(results) == 1
    assert results[0].chunk.filename == "cats.txt"
    assert results[0].chunk.text == "cat facts"
    assert results[0].score > 0.9

    all_results = service.search("cat", limit=5)
    assert [result.chunk.filename for result in all_results] == ["cats.txt", "dogs.txt"]
