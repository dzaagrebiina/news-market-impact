"""
Step 4 - match news to trading days and build daily news-intensity variables.

Timing rule (the crucial bit)
    The close-to-close return on day t is driven by news that arrives between
    the previous close and today's close:

        window(t) = [close_{t-1}, close_t)      close = 16:00 New York time

    So an article published Friday 18:00 or Saturday counts towards MONDAY's
    return, and one published Tuesday 15:30 towards Tuesday's. Assigning news by
    calendar date instead would mix pre- and post-move articles.

Intensity
    Each article has weight 1, or 1 + FRONT_PAGE_BONUS if it ran on the front
    page. For category c on day t:

        count_{c,t} = sum of weights of category-c articles in window(t)
        x_{c,t}     = log(1 + count_{c,t})          (dampens huge news days)
        z_{c,t}     = (x_{c,t} - mean_c) / sd_c     (comparable across categories)

    A z of +2 means "unusually heavy coverage of this topic today".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config


def close_timestamps(trading_days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """16:00 New York time on each trading day, converted to UTC.

    Early-close days (e.g. the day after Thanksgiving, 13:00) are treated as
    16:00; this shifts at most a few articles by a few hours.
    """
    local = (trading_days.normalize() + pd.Timedelta(hours=config.MARKET_CLOSE_HOUR))
    return local.tz_localize(config.MARKET_TZ).tz_convert("UTC")


def assign_trading_day(articles: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Add a 'trading_day' column: the first trading day whose close is after publication."""
    # Pass the FULL price history here (not just the analysis window); otherwise
    # articles published before the window would all pile onto its first day.
    # .as_unit("ns") puts both sides on the same integer clock (pandas >= 2 may
    # store timestamps in seconds or microseconds depending on the input).
    closes = close_timestamps(trading_days).as_unit("ns")
    pub = pd.DatetimeIndex(articles["pub_time"]).tz_convert("UTC").as_unit("ns")
    # side="right": an article stamped exactly 16:00:00 belongs to the next session
    pos = np.searchsorted(closes.asi8, pub.asi8, side="right")
    out = articles.copy()
    valid = pos < len(trading_days)          # published after the last close in the data
    out["trading_day"] = pd.NaT
    out.loc[valid, "trading_day"] = trading_days[pos[valid]]
    out["trading_day"] = pd.to_datetime(out["trading_day"])
    return out.dropna(subset=["trading_day"])


def article_weights(articles: pd.DataFrame) -> pd.Series:
    return 1 + config.FRONT_PAGE_BONUS * articles["front_page"].astype(int)


def daily_intensity(articles: pd.DataFrame, trading_days: pd.DatetimeIndex,
                    use_front_page_weight: bool = True,
                    exclude_market_wrap: bool = config.EXCLUDE_MARKET_WRAP) -> pd.DataFrame:
    """One row per trading day: weighted counts, log intensities and z-scores per category."""
    arts = articles[~articles["market_wrap"]] if exclude_market_wrap else articles
    w = article_weights(arts) if use_front_page_weight else pd.Series(1, index=arts.index)

    daily = pd.DataFrame(index=trading_days)
    daily.index.name = "date"
    for cat in config.CATEGORIES:
        mask = arts[f"is_{cat}"]
        counts = w[mask].groupby(arts.loc[mask, "trading_day"]).sum()
        daily[f"n_{cat}"] = counts.reindex(trading_days, fill_value=0).astype(float).to_numpy()
    total = w.groupby(arts["trading_day"]).sum()
    daily["n_total"] = total.reindex(trading_days, fill_value=0).astype(float).to_numpy()

    for cat in config.CATEGORIES:
        x = np.log1p(daily[f"n_{cat}"])
        sd = x.std(ddof=0)
        daily[f"z_{cat}"] = (x - x.mean()) / sd if sd > 0 else 0.0
    return daily


def build_daily_dataset(prices: pd.DataFrame, articles: pd.DataFrame,
                        analysis_start: pd.Timestamp, **intensity_kwargs) -> pd.DataFrame:
    """Join price variables with news intensities for the analysis window only."""
    window = prices[prices.index >= analysis_start].copy()
    intensity = daily_intensity(articles, window.index, **intensity_kwargs)
    data = window.join(intensity)
    # yesterday's move, taken from the full history so the first window day has one too
    data["surprise_lag1"] = prices["surprise"].shift(1).reindex(data.index)
    data["abs_ret_lag1"] = prices["abs_ret"].shift(1).reindex(data.index)
    data["log_gap"] = np.log(data["gap_days"])
    return data
