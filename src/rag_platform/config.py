"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal
from urllib.parse import quote

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
Environment = Literal["local", "test", "staging", "production"]


class Settings(BaseSettings):
    """Runtime settings for the API and its infrastructure adapters."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Enterprise RAG Platform"
    app_env: Environment = "local"
    log_level: LogLevel = "INFO"

    postgres_user: str = "rag"
    postgres_password: str = "rag_local_only"
    postgres_db: str = "rag"
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    @property
    def database_url(self) -> str:
        """Return a libpq-compatible connection URL."""
        user = quote(self.postgres_user, safe="")
        password = quote(self.postgres_password, safe="")
        database = quote(self.postgres_db, safe="")

        host = self.postgres_host
        if ":" in host and not (host.startswith("[") and host.endswith("]")):
            host = f"[{host}]"

        return f"postgresql://{user}:{password}@{host}:{self.postgres_port}/{database}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
