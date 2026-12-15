"""Pandera schemas: the contract for the raw file and for the cleaned dataset.

Two stages on purpose:
  * RawBankSchema   - the file's shape, types and plausible ranges (checked before cleaning).
  * CleanBankSchema - the modeling contract, including the allowed category values.
"""

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors
from pandera.typing import Series

from bankml.data.constants import (
    CATEGORICAL_ENUMS,
    MAX_DAY_IN_MONTH,
    MONTHS,
    YES_NO,
)
from bankml.exceptions import DataValidationError


def _values(column: str) -> list[str]:
    return [member.value for member in CATEGORICAL_ENUMS[column]]


class RawBankSchema(pa.DataFrameModel):
    """The downloaded CSV, before any cleaning."""

    age: Series[int] = pa.Field(ge=18, le=100)
    job: Series[str]
    marital: Series[str]
    education: Series[str]
    default: Series[str] = pa.Field(isin=list(YES_NO))
    balance: Series[int]
    housing: Series[str] = pa.Field(isin=list(YES_NO))
    loan: Series[str] = pa.Field(isin=list(YES_NO))
    contact: Series[str]
    day: Series[int] = pa.Field(ge=1, le=31)
    month: Series[str] = pa.Field(isin=list(MONTHS))
    duration: Series[int] = pa.Field(ge=0)
    campaign: Series[int] = pa.Field(ge=1)
    pdays: Series[int] = pa.Field(ge=-1)
    previous: Series[int] = pa.Field(ge=0)
    poutcome: Series[str]
    y: Series[str] = pa.Field(isin=list(YES_NO))

    class Config:
        strict = True  # unexpected or missing columns are errors

    @pa.dataframe_check
    @classmethod
    def day_exists_in_month(cls, df: pd.DataFrame) -> pd.Series:
        """Reject impossible dates such as 30 February."""
        limit = df["month"].map({name: MAX_DAY_IN_MONTH[num] for name, num in MONTHS.items()})
        return df["day"] <= limit


class CleanBankSchema(pa.DataFrameModel):
    """The cleaned dataset that every later step (splits, features, models) can rely on."""

    source_row: Series[int] = pa.Field(ge=0, unique=True)
    age: Series[int] = pa.Field(ge=18, le=100)
    job: Series[str] = pa.Field(isin=_values("job"), nullable=True)
    marital_status: Series[str] = pa.Field(isin=_values("marital_status"))
    education: Series[str] = pa.Field(isin=_values("education"), nullable=True)
    has_credit_default: Series[bool]
    balance: Series[int]
    has_housing_loan: Series[bool]
    has_personal_loan: Series[bool]
    contact_channel: Series[str] = pa.Field(isin=_values("contact_channel"), nullable=True)
    contact_day: Series[int] = pa.Field(ge=1, le=31)
    contact_month: Series[int] = pa.Field(ge=1, le=12)
    call_duration_s: Series[int] = pa.Field(ge=0)
    campaign_contacts: Series[int] = pa.Field(ge=1)
    previously_contacted: Series[bool]
    days_since_prev_campaign: Series[float] = pa.Field(ge=0, nullable=True)
    previous_contacts: Series[int] = pa.Field(ge=0)
    previous_outcome: Series[str] = pa.Field(isin=_values("previous_outcome"), nullable=True)
    subscribed: Series[int] = pa.Field(isin=[0, 1])

    class Config:
        strict = True
        ordered = True

    @pa.dataframe_check
    @classmethod
    def contact_flag_matches_days(cls, df: pd.DataFrame) -> pd.Series:
        """`previously_contacted` must be exactly "days_since_prev_campaign is known"."""
        return df["previously_contacted"] == df["days_since_prev_campaign"].notna()


def _validate(schema: type[pa.DataFrameModel], df: pd.DataFrame, *, what: str) -> pd.DataFrame:
    """Validate lazily (collect every problem) and raise our own error type."""
    try:
        return pd.DataFrame(schema.validate(df, lazy=True))
    except SchemaErrors as exc:
        cases = exc.failure_cases
        examples = (
            cases[["column", "check", "failure_case"]]
            .drop_duplicates()
            .head(10)
            .to_string(index=False)
        )
        raise DataValidationError(
            f"{what} failed validation with {len(cases)} problem(s). First ones:\n{examples}"
        ) from exc


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Check the raw DataFrame against RawBankSchema."""
    return _validate(RawBankSchema, df, what="Raw data")


def validate_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Check the cleaned DataFrame against CleanBankSchema."""
    return _validate(CleanBankSchema, df, what="Clean data")
