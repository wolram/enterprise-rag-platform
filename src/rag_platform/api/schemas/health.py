"""Response models for health endpoints."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Liveness response payload."""

    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str
