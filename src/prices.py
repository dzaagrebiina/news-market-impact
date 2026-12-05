"""
Step 1 - S&P 500 prices, returns and "surprise" magnitude.

Why not just use |return|?
    Volatility clusters: after a big shock the index keeps moving a lot for
    days, whatever the news. A 1.5% move is huge in a calm month and ordinary
    in a turbulent one. So every daily move is scaled by the volatility the
    market EXPECTED that morning, estimated with a GARCH(1,1) model:

        r_t      = mu + e_t,           e_t = sigma_t * z_t
        sigma_t^2 = omega + alpha * e_{t-1}^2 + beta * sigma_{t-1}^2

    sigma_t only uses information up to day t-1, so

        surprise_t = |e_t| / sigma_t

    measures how unusual day t was given everything known beforehand.
    The model parameters are estimated on the burn-in years BEFORE the
    analysis window (no look-ahead), then applied unchanged to the window.
"""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd
import requests
from arch import arch_model

import config


def download_prices(start: date, end: date) -> pd.DataFrame:
    """Daily OHLC for the S&P 500. Tries Yahoo Finance first, then FRED (close only).

    Returns a DataFrame indexed by trading date (DatetimeIndex, no time zone)
    with at least a 'close' column.
    """
    try:
        return _download_yahoo(start, end)
    except Exception as exc:  # network errors, Yahoo API changes, empty frames
        print(f"[prices] Yahoo Finance failed ({exc}); falling back to FRED.")
        return _download_fred(start, end)


def _download_yahoo(start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    # end is exclusive in yfinance, so add one day to include `end` itself
    raw = yf.Ticker(config.TICKER).history(
        start=str(start), end=str(pd.Timestamp(end) + pd.Timedelta(days=1)),
        auto_adjust=False, actions=False,
    )
    if raw.empty:
        raise ValueError("empty response")
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close"]]
    df.index = pd.DatetimeIndex(raw.index.tz_localize(None).normalize(), name="date")
    return df.astype(float)


def _download_fred(start: date, end: date) -> pd.DataFrame:
    url = (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={config.FRED_SERIES}"
        f"&cosd={start}&coed={end}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    raw = pd.read_csv(io.StringIO(resp.text), na_values=".")
    raw.columns = ["date", "close"]          # first column is the date whatever its name
    raw["date"] = pd.to_datetime(raw["date"])
    df = raw.dropna().set_index("date")
    if df.empty:
        raise ValueError("FRED returned no data")
    return df.astype(float)


def add_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Add percentage log returns.

    ret         close-to-close, the main variable (100 * ln(C_t / C_{t-1}))
    ret_night   previous close -> today's open (only if open prices exist)
    ret_day     today's open  -> today's close
    gap_days    calendar days since the previous trading day (3 after a weekend);
                longer gaps accumulate more news, so the regression controls for it
    """
    df = prices.copy().sort_index()
    df["ret"] = 100 * np.log(df["close"] / df["close"].shift(1))
    if "open" in df.columns:
        df["ret_night"] = 100 * np.log(df["open"] / df["close"].shift(1))
        df["ret_day"] = 100 * np.log(df["close"] / df["open"])
    df["gap_days"] = df.index.to_series().diff().dt.days
    return df.dropna(subset=["ret"])


def add_garch_surprise(df: pd.DataFrame, analysis_start: pd.Timestamp) -> tuple[pd.DataFrame, pd.Series]:
    """Fit GARCH(1,1) with Student-t errors on pre-window data, apply it to all days.

    Adds columns:
        sigma      expected volatility for the day (same units as ret, %)
        surprise   |ret - mu| / sigma   (the dependent variable)
        abs_ret    |ret|                (robustness dependent variable)
    Returns (df, fitted_params).
    """
    returns = df["ret"]
    train = returns[returns.index < analysis_start]
    if len(train) < 250:
        raise ValueError(
            f"Only {len(train)} pre-window observations; need >= 250 to fit GARCH. "
            "Increase GARCH_BURNIN_YEARS."
        )

    spec = dict(mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    fitted = arch_model(train, **spec).fit(disp="off")

    # Same model on the full history, parameters frozen -> filtered sigma_t
    full = arch_model(returns, **spec).fix(fitted.params)

    out = df.copy()
    out["sigma"] = full.conditional_volatility
    out["surprise"] = (full.resid / full.conditional_volatility).abs()
    out["abs_ret"] = out["ret"].abs()
    return out, fitted.params
