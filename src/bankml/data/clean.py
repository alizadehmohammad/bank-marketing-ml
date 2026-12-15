"""Cleaning: pure functions that take a DataFrame and return a new one. No file I/O here."""

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from bankml.data.constants import (
    CATEGORICAL_ENUMS,
    CLEAN_COLUMNS,
    MISSING_TOKEN,
    MONTHS,
    NEVER_CONTACTED,
    RAW_TO_CLEAN,
    ROW_ID,
    TARGET,
    YES_NO,
)
from bankml.exceptions import DataValidationError
from bankml.utils import logged_step

logger = logging.getLogger(__name__)

_BINARY_COLUMNS = ("has_credit_default", "has_housing_loan", "has_personal_loan")


@dataclass(frozen=True, slots=True, kw_only=True)
class CleaningReport:
    """What the cleaning step did, for logs, the CLI and later documentation."""

    rows_in: int
    rows_out: int
    duplicates_dropped: int
    positive_rate: float
    missing_counts: Mapping[str, int]


@dataclass(frozen=True, slots=True, eq=False)
class CleaningResult:
    data: pd.DataFrame
    report: CleaningReport


def _map_strict(df: pd.DataFrame, column: str, mapping: Mapping[str, Any]) -> pd.Series:
    """Map values through `mapping`, raising instead of silently producing NaN."""
    mapped = df[column].map(mapping)
    unmapped = df.loc[mapped.isna(), column]
    if not unmapped.empty:
        raise DataValidationError(
            f"Column {column!r} has values outside {sorted(mapping)}: {sorted(unmapped.unique())}"
        )
    return mapped


@logged_step
def rename_and_number_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Give columns descriptive names and record each row's position in the file."""
    renamed = raw.rename(columns=RAW_TO_CLEAN)
    return renamed.assign(**{ROW_ID: range(len(renamed))})


@logged_step
def standardize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Trim, lowercase and normalise category labels ("Blue-Collar " -> "blue_collar")."""
    columns = {
        column: (
            df[column].str.strip().str.lower().str.replace("-", "_", regex=False).str.rstrip(".")
        )
        for column in [
            *CATEGORICAL_ENUMS,
            "has_credit_default",
            "has_housing_loan",
            "has_personal_loan",
            "contact_month",
            TARGET,
        ]
    }
    return df.assign(**columns)


@logged_step
def unknown_to_missing(df: pd.DataFrame) -> pd.DataFrame:
    """The source writes missing values as the string "unknown"; make them real NaN."""
    columns = {c: df[c].mask(df[c] == MISSING_TOKEN) for c in CATEGORICAL_ENUMS}
    return df.assign(**columns)


@logged_step
def encode_binary_and_month(df: pd.DataFrame) -> pd.DataFrame:
    """yes/no -> bool, month name -> 1..12, target yes/no -> 1/0."""
    columns: dict[str, pd.Series] = {
        column: _map_strict(df, column, YES_NO).astype(bool) for column in _BINARY_COLUMNS
    }
    columns[TARGET] = _map_strict(df, TARGET, YES_NO).astype("int64")
    columns["contact_month"] = _map_strict(df, "contact_month", MONTHS).astype("int64")
    return df.assign(**columns)


@logged_step
def add_contact_history(df: pd.DataFrame) -> pd.DataFrame:
    """`pdays == -1` means "never contacted"; a number must not carry that meaning.

    We keep a boolean flag and turn the sentinel into NaN, so no model can mistake
    -1 for "one day before the first contact".
    """
    days = df["days_since_prev_campaign"]
    never = days == NEVER_CONTACTED
    return df.assign(
        previously_contacted=~never,
        days_since_prev_campaign=days.mask(never).astype("float64"),
    )


@logged_step
def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates (keeping the first) without disturbing the row order."""
    subset = [c for c in df.columns if c != ROW_ID]
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def clean_bank_data(raw: pd.DataFrame) -> CleaningResult:
    """Run every cleaning step in order and report what happened."""
    prepared = (
        raw.pipe(rename_and_number_rows)
        .pipe(standardize_categories)
        .pipe(unknown_to_missing)
        .pipe(encode_binary_and_month)
        .pipe(add_contact_history)
    )
    deduped = drop_duplicate_rows(prepared).loc[:, list(CLEAN_COLUMNS)]
    report = CleaningReport(
        rows_in=len(raw),
        rows_out=len(deduped),
        duplicates_dropped=len(prepared) - len(deduped),
        positive_rate=float(deduped[TARGET].mean()) if len(deduped) else 0.0,
        missing_counts={str(c): int(n) for c, n in deduped.isna().sum().items() if n > 0},
    )
    logger.info("Cleaning report: %s", report)
    return CleaningResult(data=deduped, report=report)
