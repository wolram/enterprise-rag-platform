"""Embedding provider adapters (local sentence-transformers, AWS Bedrock)."""

from rag_platform.infrastructure.embeddings.sentence_transformers import (
    SentenceTransformerEmbeddingProvider,
)

__all__ = ["SentenceTransformerEmbeddingProvider"]
