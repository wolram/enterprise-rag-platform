"""Map API, domain, validation, and unexpected errors to the HTTP envelope."""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag_platform.api.middleware import get_request_id
from rag_platform.api.schemas.errors import ErrorDetail, ErrorResponse, ValidationIssue
from rag_platform.domain.exceptions import (
    DocumentParseError,
    DomainError,
    EmbeddingError,
    EmptyDocumentError,
    IngestionError,
    InvalidDocumentError,
    InvalidQueryError,
    SearchError,
    StorageError,
    UnsupportedDocumentFormatError,
)

logger = logging.getLogger(__name__)

_ERROR_DESCRIPTIONS: dict[int, str] = {
    400: "Invalid request",
    404: "Resource not found",
    413: "Uploaded file exceeds the configured size limit",
    415: "Unsupported document format",
    422: "Validation or processing error",
    500: "Unexpected server error",
    503: "Dependency unavailable",
}

_HTTP_ERROR_CODES: dict[int, str] = {
    404: "not_found",
    405: "method_not_allowed",
    413: "payload_too_large",
}


class ApiError(Exception):
    """An HTTP-layer error with an explicit status code, code, and safe message."""

    def __init__(
        self,
        *,
        status_code: int,
        code: str,
        message: str,
        details: list[ValidationIssue] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details


def error_responses(*status_codes: int) -> dict[int | str, dict[str, Any]]:
    """Build OpenAPI response metadata for the shared error envelope."""
    return {
        status_code: {
            "model": ErrorResponse,
            "description": _ERROR_DESCRIPTIONS.get(status_code, "Error response"),
        }
        for status_code in status_codes
    }


def classify_domain_error(exc: DomainError) -> tuple[int, str]:
    """Return the HTTP status and stable error code for a domain error."""
    if isinstance(exc, UnsupportedDocumentFormatError):
        return 415, "unsupported_document_format"
    if isinstance(exc, InvalidDocumentError):
        return 400, "invalid_document"
    if isinstance(exc, DocumentParseError):
        return 422, "document_parse_error"
    if isinstance(exc, EmptyDocumentError):
        return 422, "empty_document"
    if isinstance(exc, EmbeddingError):
        return 503, "embedding_unavailable"
    if isinstance(exc, StorageError):
        return 503, "storage_unavailable"
    if isinstance(exc, InvalidQueryError):
        return 422, "invalid_query"
    if isinstance(exc, SearchError):
        return 400, "search_error"
    if isinstance(exc, IngestionError):
        return 400, "ingestion_error"
    return 400, "domain_error"


def _error_response(
    request: Request,
    *,
    status_code: int,
    code: str,
    message: str,
    details: list[ValidationIssue] | None = None,
) -> JSONResponse:
    request_id = get_request_id(request)
    payload = ErrorResponse(
        error=ErrorDetail(
            code=code,
            message=message,
            request_id=request_id,
            details=details,
        )
    )
    headers = {"X-Request-ID": request_id} if request_id is not None else None
    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(mode="json"),
        headers=headers,
    )


async def _handle_api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)
    return _error_response(
        request,
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        details=exc.details,
    )


async def _handle_domain_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, DomainError)
    status_code, code = classify_domain_error(exc)
    logger.warning(
        "request failed with domain error",
        extra={
            "request_id": get_request_id(request),
            "code": code,
            "status_code": status_code,
            "path": request.url.path,
        },
    )
    return _error_response(
        request,
        status_code=status_code,
        code=code,
        message=str(exc) or "Request failed",
    )


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    issues = [
        ValidationIssue(
            field=".".join(str(part) for part in error["loc"]),
            message=str(error["msg"]),
            type=str(error["type"]),
        )
        for error in exc.errors()
    ]
    logger.warning(
        "request validation failed",
        extra={
            "request_id": get_request_id(request),
            "status_code": 422,
            "path": request.url.path,
            "issue_count": len(issues),
        },
    )
    return _error_response(
        request,
        status_code=422,
        code="validation_error",
        message="Request validation failed",
        details=issues,
    )


async def _handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)
    code = _HTTP_ERROR_CODES.get(exc.status_code, f"http_{exc.status_code}")
    message = exc.detail if isinstance(exc.detail, str) else "Request failed"
    return _error_response(
        request,
        status_code=exc.status_code,
        code=code,
        message=message,
    )


async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.error(
        "unhandled request error",
        exc_info=(type(exc), exc, exc.__traceback__),
        extra={
            "request_id": get_request_id(request),
            "status_code": 500,
            "path": request.url.path,
        },
    )
    return _error_response(
        request,
        status_code=500,
        code="internal_error",
        message="An unexpected error occurred",
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Install handlers that always return the standard error envelope."""
    app.add_exception_handler(ApiError, _handle_api_error)
    app.add_exception_handler(DomainError, _handle_domain_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(Exception, _handle_unexpected_error)
