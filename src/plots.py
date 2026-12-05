"""Step 6 - figures for the README (saved as PNG in results/figures)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

import config

# Palette: one accent hue, neutral ink, recessive grid
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
ACCENT = "#2a78d6"
ACCENT_LIGHT = "#9ec5f4"
SEQ_BLUES = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.labelcolor": INK_2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": INK_2, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 12, "axes.titlelocation": "left",
})


def _save(fig, name: str) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def coefficient_plot(table: pd.DataFrame, period: str) -> None:
    """Forest plot of regression betas with 95% CIs. Filled = significant after Holm."""
    t = table.sort_values("beta")
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axvline(0, color=BASELINE, lw=1, zorder=1)
    ax.hlines(y, t["ci_low"], t["ci_high"], color=ACCENT, lw=2, zorder=2)
    sig = t["significant_5%_holm"].to_numpy()
    ax.scatter(t["beta"][sig], y[sig], s=80, color=ACCENT, zorder=3,
               edgecolor=ACCENT, linewidth=2)
    ax.scatter(t["beta"][~sig], y[~sig], s=64, facecolor=SURFACE, edgecolor=ACCENT,
               linewidth=2, zorder=3)
    ax.set_yticks(y, t["label"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Change in move size (x expected volatility) per 1 SD more coverage")
    ax.set_title(f"Which news goes with bigger S&P 500 moves? ({period})")
    legend = [
        Line2D([], [], marker="o", ls="", color=ACCENT, markeredgecolor=ACCENT, markersize=9,
               label="Significant (Holm-adjusted p < 0.05)"),
        Line2D([], [], marker="o", ls="", markerfacecolor=SURFACE, markeredgecolor=ACCENT,
               markeredgewidth=2, markersize=8, label="Not significant"),
    ]
    ax.legend(handles=legend, loc="lower right", frameon=False, fontsize=9)
    _save(fig, "regression_coefficients.png")


def shock_day_plot(contrast: pd.DataFrame, period: str) -> None:
    c = contrast.dropna(subset=["difference"]).sort_values("difference")
    if c.empty:
        return
    y = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.axvline(0, color=BASELINE, lw=1)
    ax.barh(y, c["difference"], height=0.55, color=ACCENT, zorder=2)
    ax.errorbar(c["difference"], y, xerr=[c["difference"] - c["ci_low"], c["ci_high"] - c["difference"]],
                fmt="none", ecolor=INK_2, elinewidth=1.2, capsize=3, zorder=3)
    for yi, (_, r) in zip(y, c.iterrows()):
        ax.text(ax.get_xlim()[1], yi, f" n={r['shock_days']}", va="center", ha="left",
                fontsize=8, color=MUTED)
    ax.set_yticks(y, c["label"])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Extra move size on the category's news-shock days (x expected volatility)")
    ax.set_title(f"News-shock days vs all other days ({period})")
    _save(fig, "shock_day_contrast.png")


def surprise_timeline(data: pd.DataFrame, top: pd.DataFrame, period: str, n_labels: int = 6) -> None:
    import matplotlib.dates as mdates

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(data.index, data["surprise"], color=ACCENT, lw=1.2)
    avg = data["surprise"].mean()
    ax.axhline(avg, color=MUTED, lw=1, ls="--")
    ax.text(data.index[-1], avg, " average", va="center", ha="left", fontsize=8, color=MUTED)
    # label the biggest days; stagger labels that sit close together in time
    labelled = top.head(n_labels).assign(date=lambda d: pd.to_datetime(d["date"])).sort_values("date")
    prev_date, level = None, 0
    for _, r in labelled.iterrows():
        d = r["date"]
        level = level + 1 if prev_date is not None and (d - prev_date).days < 45 else 0
        prev_date = d
        ax.scatter([d], [r["surprise"]], s=50, color=ACCENT, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.annotate(r["dominant_category"].split(" (")[0], (d, r["surprise"]),
                    xytext=(4, 6 + 14 * level), textcoords="offset points", fontsize=8, color=INK_2,
                    arrowprops=dict(arrowstyle="-", color=BASELINE, lw=0.8) if level else None)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.set_ylim(top=data["surprise"].max() * 1.2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylabel("|move| / expected volatility")
    ax.set_title(f"Daily S&P 500 surprise and the dominant news topic on the biggest days ({period})")
    _save(fig, "surprise_timeline.png")


def coverage_heatmap(data: pd.DataFrame, period: str) -> None:
    """Weekly coverage per category, scaled to each category's own busiest week."""
    cols = [f"n_{c}" for c in config.CATEGORIES]
    weekly = data[cols].resample("W-FRI").sum()
    scaled = weekly / weekly.max().replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(11, 4))
    cmap = LinearSegmentedColormap.from_list("seq", SEQ_BLUES)
    im = ax.imshow(scaled.T.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_yticks(range(len(cols)), [config.CATEGORY_LABELS[c] for c in config.CATEGORIES])
    step = max(1, len(weekly) // 12)
    ax.set_xticks(range(0, len(weekly), step),
                  [d.strftime("%b %y") for d in weekly.index[::step]], rotation=0)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("share of the category's busiest week", color=INK_2)
    cbar.outline.set_visible(False)
    ax.set_title(f"How news coverage shifted week by week ({period})")
    _save(fig, "coverage_heatmap.png")
