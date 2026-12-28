import numpy as np
import pandas as pd
import pytest

from bankml import eda


def frame(**columns: list[object]) -> pd.DataFrame:
    return pd.DataFrame(columns)


def test_profile_columns_counts_missing() -> None:
    df = frame(a=[1.0, np.nan, 3.0], b=["x", "x", "y"])
    profile = eda.profile_columns(df)
    assert profile.loc["a", "n_missing"] == 1
    assert profile.loc["a", "pct_missing"] == pytest.approx(100 / 3)
    assert profile.loc["b", "n_unique"] == 2


def test_class_balance() -> None:
    out = eda.class_balance(frame(subscribed=[0, 0, 0, 1]))
    assert out["count"].to_dict() == {0: 3, 1: 1}
    assert out.loc[1, "share"] == pytest.approx(0.25)


def test_wilson_interval_matches_reference_values() -> None:
    low, high = eda.wilson_interval(pd.Series([5.0]), pd.Series([10.0]))
    assert low.iloc[0] == pytest.approx(0.2366, abs=1e-3)
    assert high.iloc[0] == pytest.approx(0.7634, abs=1e-3)


@pytest.mark.parametrize("positives", [0, 1, 5, 9, 10])
def test_wilson_interval_stays_inside_zero_one_and_contains_rate(positives: int) -> None:
    low, high = eda.wilson_interval(pd.Series([float(positives)]), pd.Series([10.0]))
    assert 0 <= low.iloc[0] <= positives / 10 <= high.iloc[0] <= 1


def test_rate_by_includes_missing_level_and_sorts_by_rate() -> None:
    df = frame(
        job=["a", "a", "b", "b", "b", None, None],
        subscribed=[1, 0, 0, 0, 0, 1, 1],
    )
    table = eda.rate_by(df, "job")
    assert list(table.index) == ["(missing)", "a", "b"]
    assert table.loc["(missing)", "rate"] == 1.0
    assert table.loc["b", "n"] == 3
    assert table["ci_low"].le(table["rate"]).all()


def test_rate_by_min_count_filters_small_levels() -> None:
    df = frame(job=["a", "a", "b"], subscribed=[1, 0, 1])
    assert list(eda.rate_by(df, "job", min_count=2).index) == ["a"]


def test_rate_by_handles_boolean_columns() -> None:
    df = frame(flag=[True, True, False, False], subscribed=[1, 1, 0, 1])
    table = eda.rate_by(df, "flag")
    assert table.loc["True", "rate"] == 1.0
    assert table.loc["False", "rate"] == 0.5


def test_rate_by_bins_keeps_bin_order_and_counts_missing() -> None:
    df = frame(
        x=[1.0, 5.0, 12.0, 18.0, 25.0, np.nan],
        subscribed=[0, 0, 1, 1, 1, 0],
    )
    table = eda.rate_by_bins(df, "x", [0, 10, 20, 30])
    assert table["n"].tolist() == [2, 2, 1, 1]
    assert table.index[-1] == "(missing)"
    assert table["rate"].tolist()[:3] == [0.0, 1.0, 1.0]


def test_missing_signal_only_lists_columns_with_gaps() -> None:
    df = frame(a=[1, 2, 3, 4], b=[None, 1.0, None, 2.0], subscribed=[1, 0, 1, 0])
    out = eda.missing_signal(df)
    assert list(out.index) == ["b"]
    assert out.loc["b", "rate_when_missing"] == 1.0
    assert out.loc["b", "rate_when_present"] == 0.0


def test_missing_signal_with_no_gaps_is_empty() -> None:
    assert eda.missing_signal(frame(a=[1, 2], subscribed=[0, 1])).empty


def test_numeric_summary_values() -> None:
    out = eda.numeric_summary(frame(x=[1, 2, 3, 4, 100]), ["x"])
    assert out.loc["x", "median"] == 3
    assert out.loc["x", "max"] == 100
    assert out["skew"].iloc[0] > 1  # one huge value -> strongly right-skewed


def test_univariate_auc_perfect_reversed_and_constant() -> None:
    df = frame(
        good=[1, 2, 3, 4],
        bad=[4, 3, 2, 1],
        flat=[7, 7, 7, 7],
        subscribed=[0, 0, 1, 1],
    )
    out = eda.univariate_auc(df, ["good", "bad", "flat"])
    assert out.loc["good", "auc"] == 1.0
    assert out.loc["bad", "auc"] == 0.0
    assert out.loc["flat", "auc"] == 0.5
    assert out.loc["bad", "strength"] == 1.0
    assert out.loc["flat", "strength"] == 0.0


def test_univariate_auc_skips_missing_values() -> None:
    df = frame(x=[1.0, np.nan, 3.0, 4.0], subscribed=[0, 1, 0, 1])
    out = eda.univariate_auc(df, ["x"])
    assert out.loc["x", "n_used"] == 3
    assert out.loc["x", "auc"] == 1.0  # on the 3 usable rows: 1,3 -> 0 ; 4 -> 1


def test_univariate_auc_with_one_class_is_nan() -> None:
    out = eda.univariate_auc(frame(x=[1, 2, 3], subscribed=[0, 0, 0]), ["x"])
    assert np.isnan(out["auc"].iloc[0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_univariate_auc_matches_brute_force_pair_counting(seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 6, size=60)  # integers on purpose: many ties
    y = rng.integers(0, 2, size=60)
    positives, negatives = x[y == 1], x[y == 0]
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in positives for n in negatives)
    expected = wins / (len(positives) * len(negatives))
    auc = eda.univariate_auc(frame(x=list(x), subscribed=list(y)), ["x"]).loc["x", "auc"]
    assert auc == pytest.approx(expected)


def month_frame(months: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "source_row": range(len(months)),
            "contact_month": months,
            "contact_day": [1] * len(months),
            "subscribed": [0, 1] * (len(months) // 2) + [0] * (len(months) % 2),
        }
    )


def test_month_runs_collapses_consecutive_months() -> None:
    runs = eda.month_runs(month_frame([5, 5, 5, 6, 6, 7]))
    assert runs["month"].tolist() == [5, 6, 7]
    assert runs["n_rows"].tolist() == [3, 2, 1]
    assert runs["start_row"].tolist() == [0, 3, 5]


def test_month_runs_uses_source_row_order_not_frame_order() -> None:
    df = month_frame([5, 5, 6, 6]).sample(frac=1, random_state=0)
    assert eda.month_runs(df)["month"].tolist() == [5, 6]


def test_count_year_wraps_counts_december_to_january() -> None:
    runs = eda.month_runs(month_frame([10] * 3 + [11] * 3 + [12] * 3 + [1] * 3 + [2] * 3))
    assert eda.count_year_wraps(runs, min_rows=3) == 1


def test_count_year_wraps_ignores_tiny_out_of_order_runs() -> None:
    months = [5] * 200 + [6] * 200 + [3] + [6] * 200  # one stray March row
    runs = eda.month_runs(month_frame(months))
    assert eda.count_year_wraps(runs, min_rows=100) == 0
    assert eda.count_year_wraps(runs, min_rows=1) == 1  # a phantom year, without the threshold


def test_rate_over_rows_splits_into_equal_slices() -> None:
    df = pd.DataFrame({"source_row": range(100), "subscribed": [0] * 50 + [1] * 50})
    out = eda.rate_over_rows(df, n_bins=10)
    assert out["n"].tolist() == [10] * 10
    assert out["rate"].tolist() == [0.0] * 5 + [1.0] * 5
    assert out["first_row"].is_monotonic_increasing
