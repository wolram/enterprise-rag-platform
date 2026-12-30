"""Application configuration loaded from environment variables."""

from functools import lru_cache
from typing import Literal, Self
from urllib.parse import quote

from pydantic import Field, model_validator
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

    chunk_size: int = Field(default=800, ge=1, le=100_000)
    chunk_overlap: int = Field(default=120, ge=0)

    embedding_model: str = Field(default="intfloat/multilingual-e5-small", min_length=1)
    embedding_dimension: int = Field(default=384, ge=1, le=16_000)
    embedding_batch_size: int = Field(default=32, ge=1, le=1024)

    max_upload_bytes: int = Field(default=10 * 1024 * 1024, ge=1, le=100 * 1024 * 1024)

    @model_validator(mode="after")
    def _validate_chunking(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self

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
