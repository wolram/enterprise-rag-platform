"""HTTP endpoint for similarity search over ingested chunks."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request

from rag_platform.api.dependencies import get_search_service
from rag_platform.api.errors import error_responses
from rag_platform.api.middleware import get_request_id
from rag_platform.api.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from rag_platform.application.retrieval.service import SearchService
from rag_platform.domain.entities.search import SearchFilters

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/search", tags=["retrieval"])


@router.post(
    "",
    response_model=SearchResponse,
    summary="Search ingested chunks by cosine similarity",
    responses=error_responses(400, 422, 500, 503),
)
def search_chunks(
    request: Request,
    payload: SearchRequest,
    service: Annotated[SearchService, Depends(get_search_service)],
) -> SearchResponse:
    """Embed a query and return the most similar chunks with optional filters."""
    filters = SearchFilters(
        filename=payload.filename,
        document_id=str(payload.document_id) if payload.document_id is not None else None,
    )
    active_filters = (
        filters if filters.filename is not None or filters.document_id is not None else None
    )
    results = service.search(payload.query, limit=payload.limit, filters=active_filters)
    cleaned_query = payload.query.strip()

    logger.info(
        "search completed",
        extra={
            "request_id": get_request_id(request),
            "query_length": len(cleaned_query),
            "limit": payload.limit,
            "result_count": len(results),
            "has_filename_filter": payload.filename is not None,
            "has_document_filter": payload.document_id is not None,
        },
    )
    return SearchResponse(
        query=cleaned_query,
        results=[
            SearchResultItem(
                chunk_id=result.chunk.id,
                document_id=result.chunk.document_id,
                chunk_index=result.chunk.chunk_index,
                text=result.chunk.text,
                page=result.chunk.page,
                filename=result.chunk.filename,
                content_hash=result.chunk.content_hash,
                score=result.score,
            )
            for result in results
        ],
    )
