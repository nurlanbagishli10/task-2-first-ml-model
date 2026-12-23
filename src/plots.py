"""Charts shared by the training script and the notebook."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
MODEL_NAMES = {
    "median": "Median of all sales",
    "neighbourhood_median": "Neighbourhood median",
    "ridge": "Ridge regression",
    "gradient_boosting": "Gradient boosting",
}
THOUSANDS = FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k")


def _axes(width=7.5, height=4.0, ncols=1, grid="y"):
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), layout="constrained")
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, length=0, labelsize=9)
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def _title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11)


def _finish(fig, path):
    if path:
        fig.savefig(path, dpi=150, metadata={"Software": None})
        plt.close(fig)
    return fig


def target_distribution(y, path=None):
    fig, axes = _axes(9, 3.4, ncols=2)
    axes[0].hist(y, bins=40, color=BLUE, edgecolor="white")
    axes[0].xaxis.set_major_formatter(THOUSANDS)
    _title(axes[0], f"Sale price (skew {y.skew():.2f})")
    axes[1].hist(np.log(y), bins=40, color=BLUE, edgecolor="white")
    _title(axes[1], f"log(sale price) (skew {np.log(y).skew():.2f})")
    axes[0].set_ylabel("training houses", color=MUTED, fontsize=9)
    return _finish(fig, path)


def model_comparison(metrics, path=None):
    cv = metrics["cross_validation"]
    names = list(cv)
    fig, ax = _axes(8, 3.0, grid="x")
    for row, name in enumerate(names):
        mean, std = cv[name]["mae"]["mean"], cv[name]["mae"]["std"]
        ax.errorbar(mean, row, xerr=std, fmt="o", color=BLUE, markersize=8, capsize=4)
        ax.annotate(f"${mean:,.0f}", (mean, row), xytext=(0, 8),
                    textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(names)), [MODEL_NAMES[n] for n in names])
    ax.set_ylim(len(names) - 0.5, -0.7)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(THOUSANDS)
    _title(ax, "Cross-validation mean absolute error (bar = std over 5 folds)")
    return _finish(fig, path)


def predicted_vs_actual(y_true, y_pred, path=None):
    fig, ax = _axes(6, 5.4, grid="both")
    limit = max(np.max(y_true), np.max(y_pred)) * 1.05
    ax.plot([0, limit], [0, limit], color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("perfect prediction", (limit * 0.8, limit * 0.8), xytext=(6, -12),
                textcoords="offset points", color=MUTED, fontsize=9)
    ax.scatter(y_true, y_pred, s=18, color=BLUE, alpha=0.6, edgecolor="white",
               linewidth=0.4)
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal")
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.yaxis.set_major_formatter(THOUSANDS)
    ax.set_xlabel("actual price", color=MUTED)
    ax.set_ylabel("predicted price", color=MUTED)
    _title(ax, "Test set: predicted against actual")
    return _finish(fig, path)


def error_by_band(bands, path=None):
    fig, axes = _axes(9, 3.4, ncols=2)
    labels = [f"{band}\nn={n}" for band, n in zip(bands.index, bands["houses"])]
    x = np.arange(len(bands))
    for ax, column, color, title, fmt in [
        (axes[0], "mae", BLUE, "Mean absolute error", lambda v: f"${v / 1000:,.1f}k"),
        (axes[1], "median_bias_pct", ORANGE, "Median signed error (+ means too high)",
         lambda v: f"{v:+.1f}%"),
    ]:
        bars = ax.bar(x, bands[column], width=0.6, color=color)
        ax.bar_label(bars, labels=[fmt(v) for v in bands[column]], padding=2,
                     color=INK, fontsize=8.5)
        ax.set_xticks(x, labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.margins(y=0.15)
        _title(ax, title)
    axes[0].yaxis.set_major_formatter(THOUSANDS)
    axes[1].axhline(0, color=MUTED, linewidth=0.8)
    return _finish(fig, path)


def importance(table, path=None, top=12):
    top_rows = table.head(top).iloc[::-1]
    fig, ax = _axes(8, 4.6, grid="x")
    ax.barh(top_rows.index, top_rows["mean"], xerr=top_rows["std"], height=0.6,
            color=BLUE, error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_xlabel("increase in test MAE when the column is shuffled", color=MUTED)
    _title(ax, f"Permutation importance, top {top} columns")
    return _finish(fig, path)
