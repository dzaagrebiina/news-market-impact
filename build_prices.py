"""
Step 2 - build the prices data for the 3-market, 7-sector study.

    python build_prices.py                # daily panel (downloads missing prices from Yahoo)
    python build_prices.py --minute       # also download US one-minute bars from Alpaca
    python build_prices.py --demo         # synthetic prices, no internet needed

Outputs
    data/processed/daily_panel.parquet    one row per series x trading day (4 indices + 21 baskets)
    data/processed/stock_panel.parquet    one row per stock x trading day (returns, beta, abnormal return)
    results/prices/series_summary.csv     coverage, volatility, beta, extreme days per series
    results/prices/top_surprise_days.csv  10 largest surprise days per series
    results/prices/cumulative_returns.png small multiples, one panel per sector
    results/prices/minute_coverage.csv    (with --minute) bars per day per symbol
(--demo writes to results/demo_prices/ and data/processed/demo/.)
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

import check_data
from src import daily_panel, minute_bars

ROOT = Path(__file__).resolve().parent
ANALYSIS_START = "2016-01-04"

SECTOR_LABELS = {"index": "Broad market", "ai_chips": "AI chips", "software": "Software",
                 "defence": "Defence", "autos_ev": "Autos / EV", "energy": "Energy",
                 "banks": "Banks", "staples": "Consumer staples (control)"}
# Categorical palette, validated for colour-blind separation; lines are also labelled directly.
MARKET_COLORS = {"US": "#2a78d6", "Europe": "#eb6834", "China": "#1baf7a"}
INK, INK_2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"


def synthetic_prices(universe: pd.DataFrame, start: str, end: str, seed: int = 3) -> dict:
    """Fake but realistic daily prices: GARCH index returns, stocks = beta x index + noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    n = len(days)

    def garch_path(omega=0.02, a=0.08, b=0.90, mu=0.03):
        s2, out = omega / (1 - a - b), np.empty(n)
        for t in range(n):
            e = np.sqrt(s2) * rng.standard_t(6) / np.sqrt(1.5)
            out[t] = mu + e
            s2 = omega + a * e**2 + b * s2
        return out

    prices, idx_rets = {}, {}
    for t in universe.loc[universe["role"] == "index", "ticker"]:
        r = garch_path()
        idx_rets[t] = r
        prices[t] = pd.DataFrame({"close": 100 * np.exp(np.cumsum(r) / 100)},
                                 index=pd.DatetimeIndex(days, name="date"))
    for row in universe[universe["role"] == "member"].itertuples(index=False):
        bench = daily_panel.benchmark_for(row.ticker, row.market)
        beta = rng.uniform(0.6, 1.6)
        r = beta * idx_rets[bench] + garch_path(omega=0.05, mu=0.0)
        df = pd.DataFrame({"close": 50 * np.exp(np.cumsum(r) / 100)},
                          index=pd.DatetimeIndex(days, name="date"))
        keep = rng.random(n) > 0.02                      # random missing days (holidays)
        prices[row.ticker] = df[keep]
    return prices


def _label_ends(ax, ends: list, min_gap: float = 0.07) -> None:
    """Direct labels at line ends, pushed apart vertically so they never overlap."""
    if not ends:
        return
    lo, hi = np.log10(ax.get_ylim())
    pos = sorted(((np.log10(v) - lo) / (hi - lo), m, d) for m, d, v in ends)
    placed = []
    for y, m, d in pos:
        y = max(y, placed[-1][0] + min_gap) if placed else y
        placed.append((y, m, d))
    # centre the pushed labels on the lines' true end points (push both ways)
    shift = np.mean([p[0] for p in pos]) - np.mean([p[0] for p in placed])
    placed = [(y + shift, m, d) for y, m, d in placed]
    for y, m, d in placed:
        ax.annotate(m, xy=(d, 10 ** (lo + y * (hi - lo))), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_2, annotation_clip=False)


def cumulative_plot(panel: pd.DataFrame, path: Path, title_suffix: str = "") -> None:
    """One panel per sector, one line per market, shared y-axis, direct labels."""
    sectors = list(SECTOR_LABELS)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharey=True, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    all_ends = []
    for ax, sector in zip(axes.flat, sectors):
        ax.set_facecolor(SURFACE)
        sub = panel[panel["sector"] == sector]
        if sector == "index":                            # Hang Seng is a second China index; show CSI 300
            sub = sub[sub["series"] != "HK_index"]
        ends = []
        for market, color in MARKET_COLORS.items():
            s = sub[sub["market"] == market].set_index("date")["ret"].dropna()
            if s.empty:
                continue
            level = 100 * np.exp(s.cumsum() / 100)        # value of 100 invested in Jan 2016
            ax.plot(level.index, level.to_numpy(), color=color, lw=1.6)
            ends.append((market, level.index[-1], level.iloc[-1]))
        ax.axhline(100, color="#c3c2b7", lw=0.8)
        ax.set_yscale("log")
        all_ends.append((ax, ends))
        ax.set_title(SECTOR_LABELS[sector], loc="left", fontsize=10, fontweight="bold", color=INK)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.margins(x=0.12)
    for ax, ends in all_ends:                      # after all panels: the shared y-range is final
        _label_ends(ax, ends)
    for ax in axes.flat:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.supylabel("Value of 100 invested in Jan 2016 (log scale, local currency)", fontsize=9, color=INK_2)
    fig.suptitle(f"Sector baskets by market{title_suffix}", x=0.01, ha="left",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Build the daily prices panel (and minute bars).")
    p.add_argument("--end", default=str(date.today()))
    p.add_argument("--minute", action="store_true", help="download US one-minute bars from Alpaca")
    p.add_argument("--demo", action="store_true", help="synthetic prices, no downloads")
    args = p.parse_args()

    universe = pd.read_csv(check_data.UNIVERSE)
    out_dir = ROOT / "results" / ("demo_prices" if args.demo else "prices")
    proc_dir = ROOT / "data" / "processed" / ("demo" if args.demo else "")
    out_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    # 1. Daily prices ---------------------------------------------------------------
    tickers = universe.loc[universe["role"].isin(["index", "member"])]
    if args.demo:
        prices = synthetic_prices(universe, check_data.HISTORY_START, args.end)
    else:
        prices = {}
        for i, t in enumerate(tickers["ticker"], 1):
            df = check_data.load_prices(t, check_data.HISTORY_START, args.end, check_data.fetch_yahoo)
            if df.empty:
                print(f"[prices] {t}: no data - excluded")
                continue
            prices[t] = df
            print(f"[prices] {i:>2}/{len(tickers)} {t:<11} {df.index.min().date()} .. {df.index.max().date()}")

    # 2. Panel --------------------------------------------------------------------
    panel, stocks = daily_panel.build_daily_panel(universe, prices, ANALYSIS_START)
    panel.to_parquet(proc_dir / "daily_panel.parquet", index=False)
    stocks.to_parquet(proc_dir / "stock_panel.parquet", index=False)

    summary = daily_panel.series_summary(panel, stocks)
    summary.to_csv(out_dir / "series_summary.csv", index=False)
    daily_panel.top_surprise_days(panel).to_csv(out_dir / "top_surprise_days.csv", index=False)
    cumulative_plot(panel, out_dir / "cumulative_returns.png",
                    " (synthetic demo data)" if args.demo else "")
    print(f"\n[panel] {panel['series'].nunique()} series, {panel['date'].nunique()} trading days, "
          f"{len(panel)} rows -> {(proc_dir / 'daily_panel.parquet').relative_to(ROOT)}")
    print(summary.to_string(index=False))

    # 3. Minute bars ----------------------------------------------------------------
    if args.minute and not args.demo:
        headers = minute_bars.alpaca_headers()
        symbols = minute_bars.intraday_symbols(universe)
        limiter = minute_bars.RateLimiter()
        for s in symbols:
            minute_bars.download_symbol(s, ANALYSIS_START, args.end, headers, limiter=limiter)
        cov = minute_bars.coverage(symbols)
        cov.to_csv(out_dir / "minute_coverage.csv", index=False)
        print("\n[minute] coverage\n" + cov.to_string(index=False))


if __name__ == "__main__":
    main()
