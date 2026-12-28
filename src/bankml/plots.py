"""Figure builders. They return matplotlib Figures and never touch global pyplot state."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from bankml.data.constants import LEAKY_COLUMNS, TARGET

BLUE = "#0072B2"
ORANGE = "#D55E00"
GREY = "#777777"


def histogram_edges(values: pd.Series, low: float, high: float, bins: int) -> np.ndarray:
    """Bin edges for a histogram of `values` between `low` and `high`.

    For whole-number data (age, counts, days) edges sit halfway between integers and every bin
    is an equal whole number of integers wide. Otherwise some bins would contain no possible
    value at all, and the histogram would show gaps that are not in the data.
    """
    if (values.dropna() % 1 == 0).all():
        first, last = np.floor(low), np.ceil(high)
        width = max(1, int(np.ceil((last - first + 1) / bins)))
        return np.arange(first - 0.5, last + width + 0.5, width)
    return np.linspace(low, high, bins + 1)


def plot_rate_table(table: pd.DataFrame, *, title: str, baseline: float) -> Figure:
    """Horizontal bars of subscription rate with 95% intervals and the overall rate as a line."""
    fig = Figure(figsize=(8, 0.45 * len(table) + 1.5), layout="constrained")
    ax = fig.subplots()
    ordered = table.iloc[::-1]  # so the highest rate is drawn at the top
    positions = np.arange(len(ordered))
    xerr = np.vstack([ordered["rate"] - ordered["ci_low"], ordered["ci_high"] - ordered["rate"]])
    ax.barh(positions, ordered["rate"], xerr=xerr, color=BLUE, ecolor=GREY, capsize=3)
    ax.axvline(baseline, color=ORANGE, linestyle="--", label=f"overall rate {baseline:.1%}")
    ax.set_yticks(
        positions, [f"{i}  (n={n:,})" for i, n in zip(ordered.index, ordered["n"], strict=True)]
    )
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel("subscription rate (bars show 95% interval)")
    ax.set_title(title)
    fig.legend(loc="outside lower center")
    return fig


def plot_rate_over_rows(table: pd.DataFrame, *, baseline: float) -> Figure:
    """Positive rate across the file, in original (date) order."""
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    x = (table["first_row"] + table["last_row"]) / 2
    ax.fill_between(x, table["ci_low"], table["ci_high"], color=BLUE, alpha=0.2)
    ax.plot(x, table["rate"], color=BLUE, marker="o")
    ax.axhline(baseline, color=ORANGE, linestyle="--", label=f"overall rate {baseline:.1%}")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel("row position in source file (older -> newer)")
    ax.set_ylabel("subscription rate")
    ax.set_title("Subscription rate over time")
    ax.legend()
    return fig


def plot_numeric_by_class(
    df: pd.DataFrame,
    column: str,
    *,
    target: str = TARGET,
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
    bins: int = 50,
) -> Figure:
    """Compare a numeric feature's distribution for subscribers vs non-subscribers.

    The displayed range is limited to the given quantiles so extreme outliers do not
    squash the picture. Histograms are normalised so the rare class stays visible.
    """
    values = df[column].astype("float64")
    low, high = values.quantile(list(clip_quantiles))
    edges = histogram_edges(values, low, high, bins)
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    for label, colour, name in ((0, GREY, "no"), (1, ORANGE, "yes")):
        subset = values[(df[target] == label) & values.between(low, high)]
        ax.hist(subset, bins=edges.tolist(), density=True, histtype="step",
                linewidth=2, color=colour, label=f"subscribed = {name}")  # fmt: skip
    ax.set_xlabel(f"{column} (shown between the {clip_quantiles[0]:.0%} and "
                  f"{clip_quantiles[1]:.0%} quantiles)")  # fmt: skip
    ax.set_ylabel("density")
    ax.set_title(f"{column} by outcome")
    ax.legend()
    return fig


def plot_univariate_auc(table: pd.DataFrame) -> Figure:
    """Single-feature AUC per feature; columns known only after the call are highlighted."""
    fig = Figure(figsize=(8, 0.5 * len(table) + 1.5), layout="constrained")
    ax = fig.subplots()
    ordered = table.iloc[::-1]
    colours = [ORANGE if name in LEAKY_COLUMNS else BLUE for name in ordered.index]
    ax.barh(np.arange(len(ordered)), ordered["auc"] - 0.5, left=0.5, color=colours)
    ax.axvline(0.5, color=GREY)
    ax.set_yticks(np.arange(len(ordered)), list(ordered.index))
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("ROC-AUC of the feature used alone (0.5 = no signal)")
    ax.set_title("Single-feature predictive power (orange = known only after the call)")
    return fig


def save_figure(fig: Figure, name: str, directory: Path) -> Path:
    """Save `fig` as directory/name.png and return the path."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    fig.savefig(path, dpi=150)
    return path
