"""Exploratory data analysis helpers.

Every function is pure: DataFrame in, DataFrame (or number) out. No plotting and no file I/O
here, so each one can be unit-tested. The notebook only calls these and shows the results.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from bankml.data.constants import ROW_ID, TARGET

Z_95 = 1.959963984540054
MISSING_LABEL = "(missing)"


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missing values and number of distinct values."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
            "pct_missing": df.isna().mean() * 100,
            "n_unique": df.nunique(),
        }
    )


def class_balance(df: pd.DataFrame, target: str = TARGET) -> pd.DataFrame:
    """Count and share of each target class."""
    counts = df[target].value_counts().sort_index()
    return pd.DataFrame({"count": counts, "share": counts / counts.sum()})


def wilson_interval(
    positives: pd.Series, totals: pd.Series, z: float = Z_95
) -> tuple[pd.Series, pd.Series]:
    """Wilson score interval for a proportion.

    Better than the textbook +/- 1.96*sqrt(p(1-p)/n) when n is small or p is near 0 or 1,
    which is exactly the situation for rare categories in an imbalanced dataset.
    """
    p = positives / totals
    denom = 1 + z**2 / totals
    centre = (p + z**2 / (2 * totals)) / denom
    half = z * np.sqrt(p * (1 - p) / totals + z**2 / (4 * totals**2)) / denom
    # Floating-point rounding can leave the interval ~1e-16 short of the rate itself (for
    # example 10/10 gives an upper bound of 0.9999999999999999), which would produce negative
    # error-bar lengths downstream. Pin the interval to contain the rate and stay inside [0, 1].
    low = np.minimum((centre - half).clip(lower=0.0), p)
    high = np.maximum((centre + half).clip(upper=1.0), p)
    return low, high


def _add_rate_columns(table: pd.DataFrame) -> pd.DataFrame:
    """Add rate and a 95% interval to a table that has `n` and `positives` columns."""
    low, high = wilson_interval(table["positives"], table["n"])
    return table.assign(rate=table["positives"] / table["n"], ci_low=low, ci_high=high)


def _label(value: object) -> str:
    return MISSING_LABEL if pd.isna(value) else str(value)


def _rate_table(key: pd.Series, target: pd.Series) -> pd.DataFrame:
    groups = target.groupby(key, dropna=False, observed=True)
    table = _add_rate_columns(pd.DataFrame({"n": groups.size(), "positives": groups.sum()}))
    table.index = pd.Index([_label(v) for v in table.index], name=str(key.name))
    return table


def rate_by(
    df: pd.DataFrame, column: str, *, target: str = TARGET, min_count: int = 1
) -> pd.DataFrame:
    """Subscription rate per level of `column`, highest first, with 95% intervals.

    Missing values appear as their own "(missing)" level; they are often informative.
    """
    table = _rate_table(df[column], df[target])
    return table[table["n"] >= min_count].sort_values("rate", ascending=False)


def rate_by_bins(
    df: pd.DataFrame, column: str, bins: Sequence[float], *, target: str = TARGET
) -> pd.DataFrame:
    """Subscription rate per numeric bin, in bin order (not sorted by rate)."""
    binned = pd.cut(df[column], bins=list(bins), include_lowest=True)
    return _rate_table(binned.rename(column), df[target])


def missing_signal(df: pd.DataFrame, *, target: str = TARGET) -> pd.DataFrame:
    """For every column with missing values: is "missing" itself predictive?"""
    rows = []
    for column in df.columns[df.isna().any()]:
        is_missing = df[column].isna()
        rows.append(
            {
                "column": column,
                "n_missing": int(is_missing.sum()),
                "rate_when_missing": float(df.loc[is_missing, target].mean()),
                "rate_when_present": float(df.loc[~is_missing, target].mean()),
            }
        )
    columns = ["column", "n_missing", "rate_when_missing", "rate_when_present"]
    return pd.DataFrame(rows, columns=columns).set_index("column")


def numeric_summary(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Distribution summary including tail percentiles and skewness."""
    values = df[list(columns)].astype("float64")
    quantiles = values.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).T
    quantiles.columns = pd.Index(["p01", "p25", "median", "p75", "p99"])
    summary = pd.DataFrame(
        {
            "mean": values.mean(),
            "std": values.std(),
            "min": values.min(),
            "max": values.max(),
            "skew": values.skew(),
        }
    ).join(quantiles)
    return summary[["mean", "std", "min", "p01", "p25", "median", "p75", "p99", "max", "skew"]]


def univariate_auc(
    df: pd.DataFrame, features: Sequence[str], *, target: str = TARGET
) -> pd.DataFrame:
    """ROC-AUC of each feature used on its own as a score (rows with missing values skipped).

    Computed from ranks (the Mann-Whitney U statistic), so no model is needed:
        AUC = P(random positive scores higher than random negative), ties counted as half.
    `strength` = |AUC - 0.5| * 2 ignores direction: 0 means useless, 1 means perfect.
    """
    y_all = df[target].astype(bool)
    rows = []
    for name in features:
        x = df[name].astype("float64")
        keep = x.notna()
        scores, y = x[keep], y_all[keep]
        n_pos, n_neg = int(y.sum()), int((~y).sum())
        if n_pos == 0 or n_neg == 0:
            auc = float("nan")
        else:
            ranks = scores.rank(method="average")
            auc = float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))
        rows.append({"feature": name, "auc": auc, "n_used": int(keep.sum())})
    table = pd.DataFrame(rows, columns=["feature", "auc", "n_used"]).set_index("feature")
    table["strength"] = (table["auc"] - 0.5).abs() * 2
    return table.sort_values("strength", ascending=False)


def month_runs(
    df: pd.DataFrame,
    *,
    month: str = "contact_month",
    day: str = "contact_day",
    row: str = ROW_ID,
    target: str = TARGET,
) -> pd.DataFrame:
    """Collapse the file (in original order) into runs of consecutive rows in the same month.

    The source file has no year column, only day and month, and is documented as ordered by
    date. If that is true, we see a few long runs in calendar order, not many short ones.
    """
    ordered = df.sort_values(row)
    run_id = (ordered[month] != ordered[month].shift()).cumsum().rename("run")
    runs = ordered.groupby(run_id).agg(
        month=(month, "first"),
        start_row=(row, "min"),
        end_row=(row, "max"),
        n_rows=(row, "size"),
        first_day=(day, "first"),
        last_day=(day, "last"),
        positive_rate=(target, "mean"),
    )
    return runs


def count_year_wraps(runs: pd.DataFrame, *, min_rows: int = 100) -> int:
    """How many times the calendar wraps (December -> January) across substantial runs.

    Each wrap is a new year. Runs shorter than `min_rows` are ignored so a few
    out-of-order rows cannot create phantom years.
    """
    months = runs.loc[runs["n_rows"] >= min_rows, "month"]
    return int((months.diff().dropna() < 0).sum())


def rate_over_rows(
    df: pd.DataFrame, *, n_bins: int = 10, row: str = ROW_ID, target: str = TARGET
) -> pd.DataFrame:
    """Subscription rate per equal-sized slice of the file, in original order.

    Because the file is ordered by date, this is the positive rate over time.
    """
    ordered = df.sort_values(row)
    slice_id = pd.qcut(ordered[row], q=n_bins, labels=False).rename("slice")
    grouped = ordered.groupby(slice_id).agg(
        first_row=(row, "min"),
        last_row=(row, "max"),
        n=(row, "size"),
        positives=(target, "sum"),
    )
    return _add_rate_columns(grouped)
