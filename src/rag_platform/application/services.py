"""Application service container used by the composition root."""

from dataclasses import dataclass

from rag_platform.application.ingestion.service import IngestionService
from rag_platform.application.retrieval.service import SearchService


@dataclass(frozen=True, slots=True)
class ApplicationServices:
    """The application use cases wired by an inbound adapter."""

    ingestion: IngestionService
    search: SearchService
