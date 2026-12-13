"""Charts for the report."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import config

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    }
)


def _save(fig, name):
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES / name)
    plt.close(fig)


def rate_by_band(table, title, xlabel, name):
    """Observed claims per policy-year for each band of one rating factor."""
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bars = ax.bar(table.index.astype(str), table["rate"] * 100, color=BLUE, width=0.7)
    for bar, share in zip(bars, table["share"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4, f"{share:.0%}", ha="center", fontsize=8, color=MUTED)
    ax.set_title(title)
    ax.set_xlabel(xlabel + "  (label = share of policy-years)")
    ax.set_ylabel("Claims per 100 policy-years")
    ax.grid(axis="x", visible=False)
    _save(fig, name)


def lorenz(curves, name, title, ylabel):
    fig, ax = plt.subplots(figsize=(5.4, 5.0))
    for (label, x, y), colour in zip(curves, [ORANGE, BLUE]):
        step = max(1, len(x) // 2000)
        ax.plot(x[::step], y[::step], color=colour, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="No skill")
    ax.set_title(title)
    ax.set_xlabel("Share of policy-years, safest to riskiest")
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper left")
    _save(fig, name)


def predicted_vs_actual(table, name, title, ylabel, scale=1.0):
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["actual_per_year"] * scale, width=0.38, color=BLUE, label="Actual")
    ax.bar(x + 0.2, table["predicted_per_year"] * scale, width=0.38, color=ORANGE, label="Predicted")
    ax.set_xticks(x, table["decile"].astype(str))
    ax.set_title(title)
    ax.set_xlabel("Decile of predicted risk (1 = safest tenth, 10 = riskiest)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    _save(fig, name)


def relativity_bars(table, factor, labels, base, title, name):
    """Relativities for one factor, in the factor's natural order, with the base level shown at 1.00."""
    lookup = dict(zip(table.loc[table["factor"] == factor, "level"], table.loc[table["factor"] == factor, "relativity"]))
    values = [1.0 if label == base else lookup[label] for label in labels]
    names = [f"{label} (base)" if label == base else label for label in labels]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bars = ax.bar(names, values, color=BLUE, width=0.7)
    ax.axhline(1.0, color=MUTED, linewidth=1, linestyle="--")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.03, f"{value:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_title(title)
    ax.set_ylabel("Claim frequency relative to the base level")
    ax.grid(axis="x", visible=False)
    plt.setp(ax.get_xticklabels(), fontsize=8.5)
    _save(fig, name)


def severity_histogram(amounts, name):
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.hist(amounts, bins=np.logspace(0, 5, 60), color=BLUE)
    ax.set_xscale("log")
    ax.set_title("Size of individual claims")
    ax.set_xlabel("Claim amount in euros (log scale)")
    ax.set_ylabel("Number of claims")
    _save(fig, name)


def flat_premium(table, average_cost, name):
    """What each risk group costs compared with a single premium charged to everyone."""
    ratio = table["actual_per_year"] / average_cost * 100
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    bars = ax.bar(table["decile"].astype(str), ratio, color=BLUE, width=0.7)
    ax.axhline(100, color=MUTED, linewidth=1, linestyle="--")
    ax.text(-0.45, 104, "Flat premium = 100%", color=MUTED, fontsize=8.5)
    for bar, value in zip(bars, ratio):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 4, f"{value:.0f}%", ha="center", fontsize=8.5, color=INK)
    ax.set_title("Actual claim cost of each risk group, as a share of one flat premium")
    ax.set_xlabel("Decile of predicted risk (1 = safest tenth, 10 = riskiest)")
    ax.set_ylabel("Claim cost / flat premium (%)")
    ax.grid(axis="x", visible=False)
    _save(fig, name)
