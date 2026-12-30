"""HTTP endpoint for document ingestion."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, File, Request, Response, UploadFile, status
from starlette.concurrency import run_in_threadpool

from rag_platform.api.dependencies import get_app_settings, get_ingestion_service
from rag_platform.api.errors import ApiError, error_responses
from rag_platform.api.middleware import get_request_id
from rag_platform.api.schemas.documents import DocumentSummary, IngestDocumentResponse
from rag_platform.application.ingestion.service import IngestionResult, IngestionService
from rag_platform.config import Settings

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/documents", tags=["documents"])


@router.post(
    "",
    response_model=IngestDocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a PDF or TXT document",
    responses=error_responses(400, 413, 415, 422, 500, 503),
)
async def ingest_document(
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File(description="PDF or plain-text document to ingest")],
    service: Annotated[IngestionService, Depends(get_ingestion_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> IngestDocumentResponse:
    """Read, validate, embed, and persist an uploaded document idempotently."""
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise ApiError(
            status_code=413,
            code="payload_too_large",
            message=(f"File exceeds the maximum allowed size of {settings.max_upload_bytes} bytes"),
        )

    result = await run_in_threadpool(
        service.ingest,
        filename=file.filename or "",
        content=content,
    )
    if result.already_existed:
        response.status_code = status.HTTP_200_OK

    logger.info(
        "document ingested",
        extra={
            "request_id": get_request_id(request),
            "document_id": result.document.id,
            "document_filename": result.document.filename,
            "format": result.document.format.value,
            "chunk_count": len(result.document.chunks),
            "already_existed": result.already_existed,
            "size_bytes": len(content),
        },
    )
    return _to_response(result)


def _to_response(result: IngestionResult) -> IngestDocumentResponse:
    document = result.document
    return IngestDocumentResponse(
        document=DocumentSummary(
            id=document.id,
            filename=document.filename,
            format=document.format,
            content_hash=document.content_hash,
            chunk_count=len(document.chunks),
        ),
        already_existed=result.already_existed,
    )
