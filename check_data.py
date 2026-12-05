"""
Week-1 data check: is there enough data for 10 years, for every company?

    python check_data.py                # daily prices for every ticker in data/universe.csv
    python check_data.py --alpaca       # also test Alpaca news + minute bars (needs API keys)
    python check_data.py --start 2016-01-04 --no-cache

What it checks
    Daily prices (Yahoo Finance via yfinance), per ticker:
        first and last trading day, number of days, coverage of expected trading
        days, longest gap (trading suspensions), and a status:
            OK          full period, few gaps
            LATE_START  first price after the start date -> breaks the full-period rule
            GAPS        coverage below 90% or a gap longer than 10 calendar days
            NO_DATA     ticker returns nothing (wrong symbol or delisted)
    Alpaca (optional):
        * News API: are there Benzinga articles for the first week of 2016?
        * Minute bars: are there ~390 one-minute bars for SPY on 4 Jan 2016?

Outputs
    results/data_check/price_coverage.csv   one row per ticker
    results/data_check/basket_summary.csv   one row per basket (how many members passed)
    results/data_check/data_check.md        readable report
    data/raw/prices/<ticker>.csv.gz         cached daily prices (reused by the pipeline later)

Alpaca keys: create a free account at https://alpaca.markets, generate keys for
the paper-trading account, then
    export ALPACA_API_KEY_ID="..."
    export ALPACA_API_SECRET_KEY="..."
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
UNIVERSE = ROOT / "data" / "universe.csv"
CACHE_DIR = ROOT / "data" / "raw" / "prices"
OUT_DIR = ROOT / "results" / "data_check"

HISTORY_START = "2013-01-01"  # downloads start here: 3 warm-up years for the volatility model
MIN_COVERAGE = 0.90         # share of expected trading days that must have a price
MAX_GAP_DAYS = 10           # longest allowed calendar-day gap between two prices
START_GRACE_DAYS = 7        # first price may be up to a week after the start date

ALPACA_DATA_URL = "https://data.alpaca.markets"

PriceFetcher = Callable[[str, str, str], pd.DataFrame]


# ---------------------------------------------------------------------------
# Daily prices
# ---------------------------------------------------------------------------
def fetch_yahoo(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Daily OHLCV from Yahoo Finance; empty DataFrame if nothing comes back."""
    import yfinance as yf

    raw = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns=str.lower)
    keep = [c for c in ["open", "high", "low", "close", "adj close", "volume"] if c in df.columns]
    df = df[keep]
    df.index = pd.DatetimeIndex(df.index.tz_localize(None).normalize(), name="date")
    return df[~df.index.duplicated()]


def cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.replace('^', 'IDX_')}.csv.gz"


def load_prices(ticker: str, start: str, end: str, fetch: PriceFetcher,
                use_cache: bool = True) -> pd.DataFrame:
    """Read from data/raw/prices if the cache covers [start, end], otherwise download and cache.

    A cache whose last date is more than 5 days before `end` is refreshed, so
    re-running later picks up new prices. A cache that starts after `start` is
    kept when the stock simply was not listed yet (the download would not
    reach further back either), which is detected by `meta` = first date requested.
    """
    path = cache_path(ticker)
    if use_cache and path.exists():
        cached = pd.read_csv(path, index_col="date", parse_dates=["date"])
        meta = path.with_suffix(".start")
        requested_from = meta.read_text().strip() if meta.exists() else str(cached.index.min().date())
        fresh = cached.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=5)
        if fresh and requested_from <= start:
            return cached
    df = fetch(ticker, start, end)
    if not df.empty:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
        path.with_suffix(".start").write_text(start)
    return df


def coverage_stats(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Coverage of one price series over [start, end].

    Expected trading days are approximated by weekdays (Mon-Fri); public holidays
    make full coverage about 96-98%, which is why the threshold is 90%.
    """
    if df.empty or "close" not in df.columns:
        return {"first_date": None, "last_date": None, "n_days": 0, "coverage_%": 0.0,
                "max_gap_days": None, "status": "NO_DATA"}
    closes = df["close"].dropna()
    closes = closes[(closes.index >= start - pd.Timedelta(days=31)) & (closes.index <= end)]
    if closes.empty:
        return {"first_date": None, "last_date": None, "n_days": 0, "coverage_%": 0.0,
                "max_gap_days": None, "status": "NO_DATA"}

    in_window = closes[closes.index >= start]
    first, last = closes.index.min(), closes.index.max()
    expected = len(pd.bdate_range(start, min(end, last)))
    coverage = len(in_window) / expected if expected else 0.0
    gaps = in_window.index.to_series().diff().dt.days
    max_gap = int(gaps.max()) if len(gaps.dropna()) else 0

    if first > start + pd.Timedelta(days=START_GRACE_DAYS):
        status = "LATE_START"
    elif coverage < MIN_COVERAGE or max_gap > MAX_GAP_DAYS:
        status = "GAPS"
    else:
        status = "OK"
    return {
        "first_date": first.date(), "last_date": last.date(), "n_days": int(len(in_window)),
        "coverage_%": round(100 * coverage, 1), "max_gap_days": max_gap, "status": status,
    }


def check_prices(universe: pd.DataFrame, start: str, end: str, fetch: PriceFetcher,
                 use_cache: bool = True, pause: float = 0.5) -> pd.DataFrame:
    rows = []
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    fetch_start = min(HISTORY_START, str((s - pd.Timedelta(days=31)).date()))
    for i, r in enumerate(universe.itertuples(index=False), 1):
        df = None
        try:
            df = load_prices(r.ticker, fetch_start, end, fetch, use_cache)
            stats = coverage_stats(df, s, e)
            error = ""
        except Exception as exc:          # network error, symbol error, rate limit
            stats = coverage_stats(pd.DataFrame(), s, e)
            error = f"{type(exc).__name__}: {exc}"[:200]
        rows.append({"series": r.series, "market": r.market, "sector": r.sector,
                     "ticker": r.ticker, "name": r.name, "role": r.role, **stats, "error": error})
        history_from = None if df is None or df.empty else df.index.min().date()
        rows[-1]["history_from"] = history_from
        print(f"[{i:>2}/{len(universe)}] {r.ticker:<11} history from {history_from}  "
              f"weekday coverage={stats['coverage_%']}%  longest gap={stats['max_gap_days']}d")
        if pause:
            time.sleep(pause)             # be polite to Yahoo
    return pd.DataFrame(rows)


def exchange_of(ticker: str) -> str:
    """Exchange group used for the trading calendar (Shanghai and Shenzhen share one)."""
    if "." not in ticker:
        return "US"
    suffix = ticker.rsplit(".", 1)[1]
    return "CN_A" if suffix in {"SS", "SZ"} else suffix


def apply_exchange_calendar(cov: pd.DataFrame, min_group: int = 3,
                            min_rel_coverage: float = 0.97, max_gap_excess: int = 5) -> pd.DataFrame:
    """Re-judge GAPS against each exchange's own calendar.

    The weekday rule cannot tell a suspension from a market holiday: mainland China
    closes for a week at Chinese New Year and in October (gaps of 9-11 calendar days)
    and Hong Kong has more holidays than London. So a ticker is compared with the
    other tickers on its exchange: it passes if it has >= 97% of the most complete
    ticker's trading days and its longest gap is at most 5 days longer than the
    exchange's typical longest gap. Needs >= 3 tickers on the exchange to judge.
    """
    out = cov.copy()
    out["exchange"] = out["ticker"].map(exchange_of)
    valid = out["n_days"] > 0
    grp = out[valid].groupby("exchange")
    out["rel_coverage_%"] = (100 * out["n_days"] / out["exchange"].map(grp["n_days"].max())).round(1)
    typical_gap = out["exchange"].map(grp["max_gap_days"].median())
    group_size = out["exchange"].map(grp.size()).fillna(0)
    fine = ((out["rel_coverage_%"] >= 100 * min_rel_coverage)
            & (out["max_gap_days"] <= typical_gap + max_gap_excess)
            & (group_size >= min_group))
    out.loc[(out["status"] == "GAPS") & fine, "status"] = "OK"
    out.loc[(out["status"] == "OK") & ~fine & (group_size >= min_group), "status"] = "GAPS"
    return out


def basket_summary(cov: pd.DataFrame) -> pd.DataFrame:
    members = cov[cov["role"] == "member"]
    g = members.groupby(["series", "market", "sector"], sort=False)
    out = g.agg(members=("ticker", "size"),
                passed=("status", lambda s: int((s == "OK").sum())),
                failed=("ticker", lambda t: ", ".join(
                    f"{x} ({st})" for x, st in zip(t, members.loc[t.index, "status"]) if st != "OK")))
    out["basket_ok"] = out["passed"] == out["members"]
    return out.reset_index()


# ---------------------------------------------------------------------------
# Alpaca: news and minute bars
# ---------------------------------------------------------------------------
def _alpaca_headers() -> dict | None:
    key = os.environ.get("ALPACA_API_KEY_ID")
    secret = os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        return None
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _get(url: str, headers: dict, params: dict) -> tuple[int, dict | str]:
    resp = requests.get(url, headers=headers, params=params, timeout=60)
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, resp.text[:300]


def check_alpaca_news(headers: dict) -> dict:
    """Benzinga articles in the first week of 2016 (all symbols, then one symbol)."""
    url = f"{ALPACA_DATA_URL}/v1beta1/news"
    base = {"start": "2016-01-04T00:00:00Z", "end": "2016-01-08T23:59:59Z", "limit": 50,
            "sort": "asc"}
    result = {}
    for label, extra in [("all symbols", {}), ("NVDA only", {"symbols": "NVDA"})]:
        code, body = _get(url, headers, {**base, **extra})
        if code == 200 and isinstance(body, dict):
            news = body.get("news", [])
            first = news[0] if news else {}
            result[label] = {
                "http": code, "articles_first_page": len(news),
                "more_pages": bool(body.get("next_page_token")),
                "first_created_at": first.get("created_at"),
                "first_headline": (first.get("headline") or "")[:100],
                "first_symbols": ",".join(first.get("symbols", [])[:8]),
            }
        else:
            result[label] = {"http": code, "error": str(body)[:300]}
    return result


def check_alpaca_minute_bars(headers: dict, symbol: str = "SPY") -> dict:
    """One-minute bars for the first full trading day of 2016 (09:30-16:00 New York)."""
    url = f"{ALPACA_DATA_URL}/v2/stocks/bars"
    params = {"symbols": symbol, "timeframe": "1Min", "start": "2016-01-04T14:30:00Z",
              "end": "2016-01-04T21:00:00Z", "limit": 10000, "adjustment": "raw"}
    result = {}
    for feed in ["sip", "iex"]:
        code, body = _get(url, headers, {**params, "feed": feed})
        if code == 200 and isinstance(body, dict):
            bars = (body.get("bars") or {}).get(symbol, [])
            result[feed] = {"http": code, "bars": len(bars),
                            "first": bars[0]["t"] if bars else None,
                            "last": bars[-1]["t"] if bars else None}
        else:
            result[feed] = {"http": code, "error": str(body)[:300]}
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def md_table(df: pd.DataFrame) -> str:
    def fmt(v):
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def write_report(cov: pd.DataFrame, baskets: pd.DataFrame, alpaca: dict | None,
                 start: str, end: str) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cov.to_csv(OUT_DIR / "price_coverage.csv", index=False)
    baskets.to_csv(OUT_DIR / "basket_summary.csv", index=False)

    counts = cov["status"].value_counts().to_dict()
    problems = cov[cov["status"] != "OK"]
    lines = [
        "# Data check",
        "",
        f"Window {start} to {end}. Tickers checked: {len(cov)}. "
        + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())),
        "",
        f"Baskets with all members OK: {int(baskets['basket_ok'].sum())} of {len(baskets)}.",
        "",
        "## Tickers that need attention",
        "",
        md_table(problems[["ticker", "name", "series", "status", "first_date", "coverage_%",
                           "max_gap_days", "error"]]) if len(problems) else "None.",
        "",
        "## Baskets",
        "",
        md_table(baskets),
        "",
        "## All tickers",
        "",
        md_table(cov[["ticker", "name", "series", "status", "first_date", "last_date",
                      "n_days", "coverage_%"] + (["rel_coverage_%"] if "rel_coverage_%" in cov else [])
                     + ["max_gap_days"]]),
        "",
    ]
    if alpaca is not None:
        lines += ["## Alpaca", ""]
        for section, res in alpaca.items():
            lines.append(f"**{section}**")
            lines.append("")
            for k, v in res.items():
                lines.append(f"- {k}: {v}")
            lines.append("")
        lines += [
            "Reading the Alpaca result:",
            "- News: articles with 2016 `created_at` dates = history available on your plan.",
            "- Minute bars: about 390 bars on `sip` = full-market history on your plan; "
            "`iex` alone has fewer bars (one exchange's trades only).",
            "- HTTP 403 = not included in your plan; 401 = keys wrong or not set for market data.",
        ]
    path = OUT_DIR / "data_check.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description="Check 10-year data coverage for the study universe.")
    p.add_argument("--start", default="2016-01-04")
    p.add_argument("--end", default=str(date.today()))
    p.add_argument("--alpaca", action="store_true", help="also test Alpaca news and minute bars")
    p.add_argument("--no-cache", action="store_true", help="re-download even if cached")
    args = p.parse_args()

    universe = pd.read_csv(UNIVERSE)
    print(f"Checking {len(universe)} tickers from {args.start} to {args.end}\n")
    cov = check_prices(universe, args.start, args.end, fetch_yahoo, use_cache=not args.no_cache)
    cov = apply_exchange_calendar(cov)            # final status: holidays judged per exchange
    print("\nFinal status: " + ", ".join(f"{k} {v}" for k, v in cov["status"].value_counts().items()))
    bad = cov[cov["status"] != "OK"]
    if len(bad):
        print(bad[["ticker", "name", "status", "n_days", "rel_coverage_%", "max_gap_days"]].to_string(index=False))
    baskets = basket_summary(cov)

    alpaca = None
    if args.alpaca:
        headers = _alpaca_headers()
        if headers is None:
            print("\n[alpaca] ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY not set - skipped.")
        else:
            alpaca = {}
            news = check_alpaca_news(headers)
            for label, res in news.items():
                alpaca[f"News API ({label})"] = res
            for feed, res in check_alpaca_minute_bars(headers).items():
                alpaca[f"Minute bars SPY 2016-01-04 (feed={feed})"] = res

    path = write_report(cov, baskets, alpaca, args.start, args.end)
    print(f"\nReport: {path.relative_to(ROOT)}")
    print(baskets.to_string(index=False))


if __name__ == "__main__":
    main()
