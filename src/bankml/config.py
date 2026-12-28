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
    reports_dir: Path = Path("reports")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False
    random_seed: int = Field(default=42, ge=0)

    @property
    def raw_dir(self) -> Path:
        """Where downloaded source files live."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Where cleaned datasets live."""
        return self.data_dir / "processed"

    @property
    def figures_dir(self) -> Path:
        """Where EDA and evaluation figures are saved (committed to git)."""
        return self.reports_dir / "figures"

    @property
    def clean_data_path(self) -> Path:
        """The cleaned dataset in Parquet format."""
        return self.processed_dir / "bank_clean.parquet"


@lru_cache
def get_settings() -> Settings:
    """Build settings once and reuse them."""
    return Settings()
