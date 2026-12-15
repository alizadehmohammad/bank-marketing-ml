"""Orchestration: raw CSV -> validated -> cleaned -> validated -> Parquet."""

import logging
from pathlib import Path

import pandas as pd

from bankml.data.clean import CleaningReport, clean_bank_data
from bankml.data.ingest import read_raw
from bankml.data.schema import validate_clean, validate_raw
from bankml.exceptions import DataIngestionError
from bankml.utils import atomic_path

logger = logging.getLogger(__name__)


def prepare_dataset(raw_path: Path, output_path: Path) -> CleaningReport:
    """Validate, clean and save the dataset. Nothing is written if any step fails."""
    raw = validate_raw(read_raw(raw_path))
    result = clean_bank_data(raw)
    clean = validate_clean(result.data)
    with atomic_path(output_path) as tmp:
        clean.to_parquet(tmp, index=False)
    logger.info("Wrote %d rows to %s", len(clean), output_path)
    return result.report


def read_clean(path: Path) -> pd.DataFrame:
    """Load the cleaned dataset and re-validate it (Parquet can change dtypes)."""
    if not path.exists():
        raise DataIngestionError(f"Clean data not found: {path}. Run `uv run bankml data prepare`.")
    return validate_clean(pd.read_parquet(path))
