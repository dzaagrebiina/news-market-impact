"""
US one-minute bars from Alpaca, 2016 to today, for the intraday part of the study.

Symbols: the US-listed ETFs marked `intraday_proxy` in data/universe.csv plus all
21 US basket members (same companies as the daily analysis).

Storage: one Parquet file per symbol per month in data/raw/minute/<symbol>/,
so an interrupted download resumes where it stopped. Completed months are never
downloaded again; the current month is refreshed on every run.

Size: ~390 regular-session bars a day (more with pre/after-market trading),
~2,700 trading days -> roughly 1-2 million rows per symbol. Each request returns
up to 10,000 bars, so a full download is about 150-250 requests per symbol;
at the free plan's 200 requests/minute, the full set takes roughly 10-20 minutes.

Bar timestamps are the START of the minute, in UTC. `regular` marks bars
inside the 09:30-16:00 New York session (daylight saving handled by the time zone).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
MINUTE_DIR = ROOT / "data" / "raw" / "minute"
BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
MAX_CALLS_PER_MIN = 180          # stay under the free plan's 200/minute
SIP_DELAY_MINUTES = 20           # free plan: no SIP data from the latest 15 minutes
NY = "America/New_York"

Getter = Callable[[str, dict, dict], tuple[int, dict]]


def alpaca_headers() -> dict:
    key, secret = os.environ.get("ALPACA_API_KEY_ID"), os.environ.get("ALPACA_API_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY first (see README).")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def intraday_symbols(universe: pd.DataFrame) -> list[str]:
    """US-listed ETFs (proxies) plus every US basket member.

    The basket members are very liquid (a trade almost every minute), so the
    intraday analysis can use exactly the same companies as the daily analysis;
    the thinner ETFs (ITA, IGV, KWEB) stay as checks at 5-minute frequency.
    """
    proxies = universe.loc[universe["role"] == "intraday_proxy", "ticker"].tolist()
    us_members = universe.loc[(universe["market"] == "US") & (universe["role"] == "member"),
                              "ticker"].tolist()
    return list(dict.fromkeys(proxies + us_members))


class RateLimiter:
    """Sleeps when more than `per_minute` calls happened in the last 60 seconds."""

    def __init__(self, per_minute: int = MAX_CALLS_PER_MIN, clock=time.monotonic, sleep=time.sleep):
        self.per_minute, self.clock, self.sleep, self.calls = per_minute, clock, sleep, []

    def wait(self) -> None:
        now = self.clock()
        self.calls = [t for t in self.calls if now - t < 60]
        if len(self.calls) >= self.per_minute:
            self.sleep(60 - (now - self.calls[0]) + 0.05)
        self.calls.append(self.clock())


def _http_get(url: str, headers: dict, params: dict) -> tuple[int, dict]:
    resp = requests.get(url, headers=headers, params=params, timeout=60)
    try:
        body = resp.json()
    except ValueError:
        body = {"message": resp.text[:300]}
    return resp.status_code, body


def fetch_month(symbol: str, month: pd.Period, headers: dict, get: Getter = _http_get,
                limiter: RateLimiter | None = None, feed: str = "sip") -> pd.DataFrame:
    """All one-minute bars of one symbol in one calendar month (follows next_page_token)."""
    limiter = limiter or RateLimiter()
    start = month.start_time.tz_localize("UTC")
    end = (month + 1).start_time.tz_localize("UTC")
    # The free plan refuses the most recent 15 minutes of full-market (SIP) data,
    # so a request for the current month must stop at least 20 minutes before now.
    latest_allowed = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=SIP_DELAY_MINUTES)).floor("min")
    end = min(end, latest_allowed)
    if end <= start:
        return to_frame([])
    params = {"symbols": symbol, "timeframe": "1Min", "start": start.isoformat().replace("+00:00", "Z"),
              "end": end.isoformat().replace("+00:00", "Z"), "limit": 10000,
              "adjustment": "all", "feed": feed, "sort": "asc"}
    bars, token, attempt = [], None, 0
    while True:
        if token:
            params["page_token"] = token
        limiter.wait()
        code, body = get(BARS_URL, headers, params)
        if code == 429 and attempt < 5:                 # rate limited: back off
            attempt += 1
            time.sleep(15 * attempt)
            continue
        if code != 200:
            raise RuntimeError(f"Alpaca {code} for {symbol} {month}: {body.get('message', body)}")
        attempt = 0
        bars.extend((body.get("bars") or {}).get(symbol, []))
        token = body.get("next_page_token")
        if not token:
            break
    return to_frame(bars)


def to_frame(bars: list[dict]) -> pd.DataFrame:
    cols = {"t": "time", "o": "open", "h": "high", "l": "low", "c": "close",
            "v": "volume", "n": "trades", "vw": "vwap"}
    if not bars:
        return pd.DataFrame(columns=list(cols.values()) + ["regular"])
    df = pd.DataFrame(bars).rename(columns=cols)
    df = df[[c for c in cols.values() if c in df.columns]]
    df["time"] = pd.to_datetime(df["time"], utc=True)
    local = df["time"].dt.tz_convert(NY)
    minutes = local.dt.hour * 60 + local.dt.minute
    df["regular"] = (minutes >= 9 * 60 + 30) & (minutes < 16 * 60)
    return df.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def download_symbol(symbol: str, start: str, end: str, headers: dict, get: Getter = _http_get,
                    limiter: RateLimiter | None = None, out_dir: Path = MINUTE_DIR) -> int:
    """Download every month of one symbol; returns the number of months fetched now."""
    limiter = limiter or RateLimiter()
    folder = out_dir / symbol
    folder.mkdir(parents=True, exist_ok=True)
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    current = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")
    fetched = 0
    for m in months:
        path = folder / f"{m}.parquet"
        if path.exists() and m < current:
            continue
        try:
            df = fetch_month(symbol, m, headers, get, limiter)
        except RuntimeError as exc:
            if m == current:      # the month still in progress: try again on the next run
                print(f"[minute] {symbol} {m}: skipped for now ({exc})")
                continue
            raise
        df.to_parquet(path, index=False)
        fetched += 1
        print(f"[minute] {symbol} {m}: {len(df):>6} bars")
    return fetched


def load_minute(symbol: str, regular_only: bool = True, out_dir: Path = MINUTE_DIR) -> pd.DataFrame:
    files = sorted((out_dir / symbol).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df[df["regular"]].reset_index(drop=True) if regular_only else df


def coverage(symbols: list[str], out_dir: Path = MINUTE_DIR) -> pd.DataFrame:
    """Per symbol: trading days with data and average regular-session bars per day."""
    rows = []
    for s in symbols:
        df = load_minute(s, out_dir=out_dir)
        if df.empty:
            rows.append({"symbol": s, "days": 0})
            continue
        day = df["time"].dt.tz_convert(NY).dt.date
        per_day = df.groupby(day).size()
        rows.append({"symbol": s, "first_day": per_day.index.min(), "last_day": per_day.index.max(),
                     "days": len(per_day), "avg_bars_per_day": round(per_day.mean(), 1),
                     "days_under_300_bars": int((per_day < 300).sum())})
    return pd.DataFrame(rows)
