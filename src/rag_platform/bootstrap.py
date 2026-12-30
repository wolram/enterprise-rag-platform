"""Composition root: build the local application services from settings."""

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService
from rag_platform.application.services import ApplicationServices
from rag_platform.config import Settings
from rag_platform.domain.entities.chunking import ChunkingConfig
from rag_platform.domain.entities.documents import DocumentFormat
from rag_platform.infrastructure.database.postgres import PostgresDocumentRepository
from rag_platform.infrastructure.document_loaders import PdfDocumentLoader, TxtDocumentLoader
from rag_platform.infrastructure.embeddings import SentenceTransformerEmbeddingProvider


def build_local_services(settings: Settings) -> ApplicationServices:
    """Wire lazy local embeddings, PostgreSQL + pgvector, and document loaders.

    Construction performs no network access and opens no database connection.
    """
    embedding_provider = SentenceTransformerEmbeddingProvider(
        model_name=settings.embedding_model,
        dimension=settings.embedding_dimension,
        batch_size=settings.embedding_batch_size,
    )
    repository = PostgresDocumentRepository(
        settings.database_url,
        dimension=settings.embedding_dimension,
    )
    ingestion = IngestionService(
        loaders={
            DocumentFormat.PDF: PdfDocumentLoader(),
            DocumentFormat.TXT: TxtDocumentLoader(),
        },
        repository=repository,
        chunking=ChunkingConfig(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        embedding_provider=embedding_provider,
    )
    search = SearchService(
        embedding_provider=embedding_provider,
        vector_store=repository,
    )
    return ApplicationServices(ingestion=ingestion, search=search)
