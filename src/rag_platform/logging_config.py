"""Logging configuration for the application."""

import logging

from rag_platform.config import Settings

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def configure_logging(settings: Settings) -> None:
    """Configure process logging from the application settings."""
    logging.basicConfig(level=settings.log_level, format=_LOG_FORMAT, force=True)
