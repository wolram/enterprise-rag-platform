"""Health check endpoints."""

from fastapi import APIRouter, Request

from rag_platform import __version__
from rag_platform.api.schemas.health import HealthResponse
from rag_platform.config import Settings

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
def health(request: Request) -> HealthResponse:
    """Return application liveness metadata."""
    settings: Settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=__version__,
        environment=settings.app_env,
    )
