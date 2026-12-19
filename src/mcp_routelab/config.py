"""Application settings, read from environment variables (prefix ROUTELAB_) or a .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ROUTELAB_",
        env_file=".env",
        extra="ignore",
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["text", "json"] = "text"
    data_dir: Path = Path("data")
    default_top_k: int = Field(default=5, ge=1, le=50)
    catalog_path: Path = Path("data/raw/mcp_tools_with_embedding.json")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "ROUTELAB_GOOGLE_API_KEY"),
    )
    generator_model: str = "gemini-3.5-flash-lite"
    judge_model: str | None = None
    upstreams_file: Path = Path("routelab.json")
    retriever: Literal["bm25", "dense", "hybrid"] = "dense"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, read once."""
    return Settings()
