import io
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from bankml import eda, plots


def sample_frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, size=n)
    return pd.DataFrame(
        {
            "source_row": range(n),
            "job": rng.choice(["a", "b", "c"], size=n),
            "age": rng.integers(18, 90, size=n),
            "call_duration_s": rng.integers(0, 1000, size=n) + 400 * y,
            "subscribed": y,
        }
    )


def test_plot_rate_table_returns_figure_with_baseline() -> None:
    df = sample_frame()
    fig = plots.plot_rate_table(eda.rate_by(df, "job"), title="job", baseline=0.5)
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].patches) == 3  # one bar per level


def test_plot_rate_over_rows() -> None:
    fig = plots.plot_rate_over_rows(eda.rate_over_rows(sample_frame()), baseline=0.5)
    assert isinstance(fig, Figure)


def test_plot_numeric_by_class_draws_both_classes() -> None:
    fig = plots.plot_numeric_by_class(sample_frame(), "age")
    assert len(fig.axes[0].patches) > 0
    legend = fig.axes[0].get_legend()
    assert legend is not None
    assert len(legend.get_texts()) == 2


def test_plot_univariate_auc_highlights_leaky_columns() -> None:
    table = eda.univariate_auc(sample_frame(), ["age", "call_duration_s"])
    fig = plots.plot_univariate_auc(table)
    colours = {tuple(p.get_facecolor()) for p in fig.axes[0].patches}
    assert to_rgba(plots.ORANGE) in colours
    assert to_rgba(plots.BLUE) in colours


def test_save_figure_writes_png(tmp_path: Path) -> None:
    fig = plots.plot_rate_over_rows(eda.rate_over_rows(sample_frame()), baseline=0.5)
    path = plots.save_figure(fig, "demo", tmp_path / "nested" / "figures")
    assert path.name == "demo.png"
    assert path.read_bytes().startswith(b"\x89PNG")


def test_plot_rate_table_survives_groups_with_zero_and_full_rates() -> None:
    # Regression: rounding made the interval miss the rate by ~1e-16, which gave matplotlib
    # a negative error-bar length and crashed the plot.
    df = pd.DataFrame({"job": ["a"] * 10 + ["b"] * 10, "subscribed": [1] * 10 + [0] * 10})
    fig = plots.plot_rate_table(eda.rate_by(df, "job"), title="t", baseline=0.5)
    assert isinstance(fig, Figure)


def test_histogram_edges_leave_no_empty_bins_for_whole_numbers() -> None:
    # Regression: 50 equal-width bins over integer ages 23..71 are 0.96 wide, so some bins
    # contained no integer and the histogram showed a gap that is not in the data.
    ages = pd.Series(np.repeat(np.arange(23, 72), 10))
    naive_counts, _ = np.histogram(ages, bins=50, range=(23, 71))
    assert (naive_counts == 0).any()

    edges = plots.histogram_edges(ages, 23, 71, bins=50)
    counts, _ = np.histogram(ages, bins=edges)
    assert (counts > 0).all()


def test_histogram_edges_use_plain_linspace_for_continuous_data() -> None:
    values = pd.Series([0.1, 0.25, 0.7, 1.3])
    edges = plots.histogram_edges(values, 0.0, 2.0, bins=4)
    assert edges.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0]


def test_histogram_edges_wide_integer_range_uses_equal_integer_widths() -> None:
    balances = pd.Series(np.arange(-627, 13_166))
    edges = plots.histogram_edges(balances, -627, 13_165, bins=50)
    widths = np.diff(edges)
    assert len(set(widths)) == 1
    assert widths[0] == int(widths[0])


def test_rate_axis_labels_are_not_rounded_misleadingly() -> None:
    # Regression: ticks 2.5% apart were all labelled with 0 decimals ("2%", "8%", "12%").
    table = pd.DataFrame(
        {"n": [100, 100], "rate": [0.05, 0.17], "ci_low": [0.03, 0.15], "ci_high": [0.07, 0.19]},
        index=["a", "b"],
    )
    fig = plots.plot_rate_table(table, title="t", baseline=0.1)
    fig.savefig(io.BytesIO())  # render so tick labels exist
    ax = fig.axes[0]
    ticks = [float(v) for v in ax.get_xticks() if 0 <= v <= 0.2]
    labels = [ax.xaxis.get_major_formatter()(v) for v in ticks]
    assert len(set(labels)) == len(labels)
    for tick, label in zip(ticks, labels, strict=True):
        assert abs(float(label.rstrip("%")) / 100 - tick) < 1e-9  # label reads back as the tick
