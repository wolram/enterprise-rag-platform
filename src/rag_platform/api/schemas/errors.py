"""Error response schemas for the public HTTP contract."""

from pydantic import BaseModel


class ValidationIssue(BaseModel):
    """A single request-validation failure with its field location."""

    field: str
    message: str
    type: str


class ErrorDetail(BaseModel):
    """Stable machine-readable error information returned to clients."""

    code: str
    message: str
    request_id: str | None = None
    details: list[ValidationIssue] | None = None


class ErrorResponse(BaseModel):
    """Envelope used for every non-success HTTP response."""

    error: ErrorDetail
