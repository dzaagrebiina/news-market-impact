"""
Synthetic data with a KNOWN answer, used by the tests and by `--demo`.

The fake world:
    * returns follow a GARCH(1,1) process on business days;
    * every category produces a steady trickle of articles;
    * on random "geopolitical shock" days a burst of geopolitics articles
      appears AND the day's move is 2.5x larger; on "trade shock" days trade
      articles burst and the move is 1.7x larger; all other categories have
      NO effect on prices;
    * "Stocks tumble as oil prices jump" market-wrap stories are written AFTER
      big moves (reverse causality), mentioning oil.

A correct pipeline must therefore rank geopolitics first, trade second, and
must not credit energy news once market-wrap stories are excluded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config

TEMPLATES = {
    "monetary_policy": ["Federal Reserve Signals Patience on Interest Rates",
                        "Fed Officials Debate the Next Rate Cut",
                        "Powell Says the Central Bank Will Watch the Data"],
    "macro_data": ["Inflation Cools in Latest Consumer Price Index",
                   "Jobs Report Shows Hiring Slowdown",
                   "Economists See Recession Risk Rising"],
    "trade_policy": ["New Tariffs on Steel Imports Take Effect",
                     "Trade Talks Stall Over Export Controls",
                     "Tariffs Squeeze Small Importers"],
    "geopolitics": ["Missile Attacks Escalate Conflict in the Region",
                    "Sanctions Tighten as Cease-Fire Talks Fail",
                    "Military Buildup Near Taiwan Raises Alarm"],
    "us_politics": ["Senate Republicans Push Budget Bill",
                    "Government Shutdown Looms as Congress Deadlocks",
                    "Supreme Court Weighs Election Case"],
    "corporate": ["Quarterly Earnings Beat Forecasts at Retail Giant",
                  "Merger Talks Collapse Between Rivals",
                  "Chief Executive Steps Down After Weak Quarter"],
    "tech_innovation": ["Artificial Intelligence Start-Ups Race for Chips",
                        "Data Center Boom Strains the Power Grid",
                        "Chipmakers Unveil New Semiconductors"],
    "energy_commodities": ["Oil Prices Climb as OPEC Cuts Output",
                           "Natural Gas Prices Spike in Cold Snap",
                           "Crude Inventories Fall Sharply"],
    "climate_sustainability": ["Climate Rules Tighten Emissions Limits",
                               "Hurricane Season Brings Heavy Flooding",
                               "Solar Installations Hit a Record"],
}
SECTIONS = {"geopolitics": "World", "trade_policy": "Business", "corporate": "Business",
            "monetary_policy": "Business", "macro_data": "Business",
            "tech_innovation": "Technology", "energy_commodities": "Business",
            "climate_sustainability": "Climate", "us_politics": "U.S."}

SHOCK_EFFECT = {"geopolitics": 2.5, "trade_policy": 1.7}
SHOCK_PROB = {"geopolitics": 0.08, "trade_policy": 0.08}


def make_demo(price_start, analysis_start, end, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (prices, articles) in the same formats the real downloaders produce."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(price_start, end)
    n = len(days)

    shock = {c: rng.random(n) < p for c, p in SHOCK_PROB.items()}
    multiplier = np.ones(n)
    for c, eff in SHOCK_EFFECT.items():
        multiplier = np.where(shock[c], multiplier * eff, multiplier)

    # GARCH(1,1) returns in percent
    omega, alpha, beta = 0.02, 0.08, 0.90
    sigma2 = omega / (1 - alpha - beta)
    rets = np.empty(n)
    for t in range(n):
        e = np.sqrt(sigma2) * rng.standard_normal()
        rets[t] = 0.04 + e * multiplier[t]       # news shock scales today's move only
        sigma2 = omega + alpha * e**2 + beta * sigma2
    close = 5000 * np.exp(np.cumsum(rets) / 100)
    prices = pd.DataFrame({"close": close}, index=pd.DatetimeIndex(days, name="date"))
    prices["open"] = prices["close"].shift(1).fillna(prices["close"].iloc[0])

    # Articles: only needed from the start of the analysis window
    closes = (days.normalize() + pd.Timedelta(hours=16)).tz_localize(config.MARKET_TZ)
    rows = []
    in_window = np.where(days >= pd.Timestamp(analysis_start))[0]
    for t in in_window:
        lo, hi = closes[t - 1], closes[t]
        span = (hi - lo).total_seconds()

        def add(headline, section, front=False, tags=""):
            ts = lo + pd.Timedelta(seconds=float(rng.uniform(1, span - 1)))
            rows.append({
                "id": f"demo-{len(rows)}", "pub_time": ts.tz_convert("UTC"),
                "headline": headline, "abstract": "Analysts said the development could matter.",
                "tags": tags, "section": section, "news_desk": section, "material": "News",
                "document_type": "article", "front_page": front, "url": "",
            })

        for cat, heads in TEMPLATES.items():
            k = rng.poisson(3)
            if cat in shock and shock[cat][t]:
                k += rng.poisson(15)
            for _ in range(k):
                add(heads[rng.integers(len(heads))], SECTIONS[cat], front=rng.random() < 0.1)
        # noise that the section filter must remove
        add("A War Epic Returns to the Stage", "Arts")
        # reverse causality: wrap stories written because the market moved
        n_wrap = int(round(2 * abs(rets[t]) / 0.8))
        for _ in range(n_wrap):
            add("Stocks Tumble as Oil Prices Jump", "Business", tags="Stocks and Bonds")

    articles = pd.DataFrame(rows).sort_values("pub_time").reset_index(drop=True)
    return prices, articles
