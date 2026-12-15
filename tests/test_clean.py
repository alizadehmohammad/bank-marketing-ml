import pandas as pd
import pytest

from bankml.data.clean import (
    add_contact_history,
    clean_bank_data,
    drop_duplicate_rows,
    encode_binary_and_month,
    rename_and_number_rows,
    standardize_categories,
    unknown_to_missing,
)
from bankml.data.constants import CLEAN_COLUMNS
from bankml.exceptions import DataValidationError
from tests.conftest import make_raw_frame, make_raw_row


def test_column_order_and_names(raw_df: pd.DataFrame) -> None:
    cleaned = clean_bank_data(raw_df).data
    assert list(cleaned.columns) == list(CLEAN_COLUMNS)


def test_report_counts(raw_df: pd.DataFrame) -> None:
    result = clean_bank_data(raw_df)
    assert result.report.rows_in == 6
    assert result.report.rows_out == 5
    assert result.report.duplicates_dropped == 1
    assert result.report.positive_rate == pytest.approx(2 / 5)
    assert result.report.missing_counts["education"] == 1


def test_input_is_not_mutated(raw_df: pd.DataFrame) -> None:
    before = raw_df.copy()
    clean_bank_data(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)


def test_rename_and_number_rows(raw_df: pd.DataFrame) -> None:
    out = rename_and_number_rows(raw_df)
    assert "marital_status" in out.columns
    assert "marital" not in out.columns
    assert out["source_row"].tolist() == list(range(len(raw_df)))


def test_standardize_categories_normalises_labels() -> None:
    df = rename_and_number_rows(
        make_raw_frame(
            [
                make_raw_row(job=" Blue-Collar ", month="MAY"),
                make_raw_row(job="admin."),
                make_raw_row(job="self-employed"),
            ]
        )
    )
    out = standardize_categories(df)
    assert out["job"].tolist() == ["blue_collar", "admin", "self_employed"]
    assert out["contact_month"].iloc[0] == "may"


def test_unknown_becomes_missing() -> None:
    df = standardize_categories(
        rename_and_number_rows(make_raw_frame([make_raw_row(education="unknown")]))
    )
    out = unknown_to_missing(df)
    assert pd.isna(out.loc[0, "education"])
    assert out.loc[0, "job"] == "management"


def test_encode_binary_and_month() -> None:
    df = standardize_categories(
        rename_and_number_rows(
            make_raw_frame([make_raw_row(default="yes", housing="no", month="dec", y="yes")])
        )
    )
    out = encode_binary_and_month(df)
    assert bool(out.loc[0, "has_credit_default"]) is True
    assert bool(out.loc[0, "has_housing_loan"]) is False
    assert out.loc[0, "contact_month"] == 12
    assert out.loc[0, "subscribed"] == 1


def test_encode_rejects_unexpected_value() -> None:
    df = standardize_categories(
        rename_and_number_rows(make_raw_frame([make_raw_row(default="maybe")]))
    )
    with pytest.raises(DataValidationError, match="has_credit_default"):
        encode_binary_and_month(df)


def test_pdays_sentinel_becomes_flag_and_nan() -> None:
    df = rename_and_number_rows(
        make_raw_frame([make_raw_row(pdays=-1), make_raw_row(pdays=0), make_raw_row(pdays=120)])
    )
    out = add_contact_history(df)
    assert out["previously_contacted"].tolist() == [False, True, True]
    assert pd.isna(out.loc[0, "days_since_prev_campaign"])
    assert out.loc[1, "days_since_prev_campaign"] == 0  # 0 days is a real value, not "never"
    assert out.loc[2, "days_since_prev_campaign"] == 120


def test_drop_duplicates_keeps_first_and_order() -> None:
    df = rename_and_number_rows(
        make_raw_frame([make_raw_row(), make_raw_row(age=50), make_raw_row()])
    )
    out = drop_duplicate_rows(df)
    assert out["source_row"].tolist() == [0, 1]  # original positions survive


def test_target_values_are_zero_one(raw_df: pd.DataFrame) -> None:
    cleaned = clean_bank_data(raw_df).data
    assert set(cleaned["subscribed"].unique()) <= {0, 1}


def test_empty_frame_is_handled() -> None:
    result = clean_bank_data(make_raw_frame([]))
    assert result.report.rows_out == 0
    assert result.report.positive_rate == 0.0
