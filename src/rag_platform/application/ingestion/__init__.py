"""Document ingestion use cases: parsing, normalisation, chunking, indexing."""

from rag_platform.application.ingestion.chunker import split_text
from rag_platform.application.ingestion.normalizer import normalize_text
from rag_platform.application.ingestion.service import IngestionResult, IngestionService

__all__ = ["IngestionResult", "IngestionService", "normalize_text", "split_text"]
