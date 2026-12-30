"""Request and response schemas for similarity search."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class SearchRequest(BaseModel):
    """A query with an optional result limit and metadata filters."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(default=5, ge=1, le=50)
    filename: str | None = Field(default=None, min_length=1, max_length=255)
    document_id: UUID | None = None


class SearchResultItem(BaseModel):
    """A retrieved chunk with traceable metadata and its cosine similarity."""

    chunk_id: str
    document_id: str
    chunk_index: int
    text: str
    page: int | None
    filename: str
    content_hash: str
    score: float


class SearchResponse(BaseModel):
    """Ranked chunks for a query, highest cosine similarity first."""

    query: str
    results: list[SearchResultItem]
