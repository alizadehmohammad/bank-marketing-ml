from typing import Any

import pandas as pd
import pytest

from bankml.data.clean import clean_bank_data
from bankml.data.schema import validate_clean, validate_raw
from bankml.exceptions import DataValidationError
from tests.conftest import make_raw_frame, make_raw_row


def test_valid_raw_data_passes(raw_df: pd.DataFrame) -> None:
    assert len(validate_raw(raw_df)) == len(raw_df)


@pytest.mark.parametrize(
    "overrides",
    [
        {"age": 5},  # too young
        {"age": 150},  # implausible
        {"default": "maybe"},  # not yes/no
        {"month": "smarch"},  # not a month
        {"day": 32},  # not a day
        {"day": 30, "month": "feb"},  # impossible date
        {"campaign": 0},  # at least one contact in the current campaign
        {"pdays": -5},  # only -1 is a valid sentinel
        {"y": "perhaps"},
    ],
)
def test_invalid_raw_values_are_rejected(overrides: dict[str, Any]) -> None:
    df = make_raw_frame([make_raw_row(), make_raw_row(**overrides)])
    with pytest.raises(DataValidationError):
        validate_raw(df)


def test_missing_column_is_rejected(raw_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError):
        validate_raw(raw_df.drop(columns=["balance"]))


def test_unexpected_column_is_rejected(raw_df: pd.DataFrame) -> None:
    with pytest.raises(DataValidationError):
        validate_raw(raw_df.assign(surprise=1))


def test_error_message_lists_all_problems() -> None:
    df = make_raw_frame([make_raw_row(age=5), make_raw_row(default="maybe")])
    with pytest.raises(DataValidationError) as excinfo:
        validate_raw(df)
    message = str(excinfo.value)
    assert "age" in message
    assert "default" in message  # lazy validation reports every problem at once


def test_clean_output_passes_clean_schema(raw_df: pd.DataFrame) -> None:
    cleaned = clean_bank_data(validate_raw(raw_df)).data
    assert len(validate_clean(cleaned)) == len(cleaned)


def test_clean_schema_rejects_unknown_category(raw_df: pd.DataFrame) -> None:
    cleaned = clean_bank_data(raw_df).data.copy()
    cleaned.loc[0, "job"] = "astronaut"
    with pytest.raises(DataValidationError):
        validate_clean(cleaned)


def test_clean_schema_rejects_inconsistent_contact_flag(raw_df: pd.DataFrame) -> None:
    cleaned = clean_bank_data(raw_df).data.copy()
    cleaned["previously_contacted"] = ~cleaned["previously_contacted"]
    with pytest.raises(DataValidationError):
        validate_clean(cleaned)
