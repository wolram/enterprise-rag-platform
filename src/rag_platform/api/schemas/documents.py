"""Request and response schemas for document ingestion."""

from pydantic import BaseModel

from rag_platform.domain.entities.documents import DocumentFormat


class DocumentSummary(BaseModel):
    """Public metadata for an ingested document."""

    id: str
    filename: str
    format: DocumentFormat
    content_hash: str
    chunk_count: int


class IngestDocumentResponse(BaseModel):
    """Result of an upload, including whether the content already existed."""

    document: DocumentSummary
    already_existed: bool
