"""Application settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables prefixed BANKML_, or from a .env file."""

    model_config = SettingsConfigDict(
        env_prefix="BANKML_",
        env_file=".env",
        extra="ignore",
        frozen=True,
    )

    data_dir: Path = Path("data")
    models_dir: Path = Path("models")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False
    random_seed: int = Field(default=42, ge=0)


@lru_cache
def get_settings() -> Settings:
    """Build settings once and reuse them."""
    return Settings()
