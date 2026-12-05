"""Tests for the daily panel and minute-bar downloader (no network)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_prices  # noqa: E402
from src import daily_panel as dp  # noqa: E402
from src import minute_bars as mb  # noqa: E402

UNIVERSE = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "universe.csv")


def _series(values, start="2013-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)))


# --------------------------------------------------------------------------- market model
def test_planted_beta_is_recovered_and_ar_is_market_free():
    rng = np.random.default_rng(1)
    m = _series(rng.normal(0.03, 1.0, 1500))
    r = 0.02 + 1.5 * m + _series(rng.normal(0, 0.8, 1500))
    mm = dp.market_model(r, m)
    late = mm.iloc[400:]
    assert abs(late["beta"].mean() - 1.5) < 0.05
    assert abs(np.corrcoef(late["ar"], late["mkt_ret"])[0, 1]) < 0.1


def test_market_model_has_no_look_ahead():
    rng = np.random.default_rng(2)
    m = _series(rng.normal(0, 1, 600))
    r = m + _series(rng.normal(0, 1, 600))
    base = dp.market_model(r, m)["ar"]
    shocked = r.copy()
    shocked.iloc[-1] += 50                      # a huge move on the last day
    after = dp.market_model(shocked, m)["ar"]
    pd.testing.assert_series_equal(base.iloc[:-1], after.iloc[:-1])


def test_garch_uses_only_past_years():
    rng = np.random.default_rng(3)
    x = _series(rng.standard_t(6, 2200) * 0.8)          # 2013 .. ~2021
    base = dp.garch_surprise(x, first_year=2016)
    changed = x.copy()
    changed[changed.index.year == 2020] *= 4             # wild 2020
    after = dp.garch_surprise(changed, first_year=2016)
    y2018 = base.index.year == 2018
    pd.testing.assert_frame_equal(base[y2018], after[y2018])
    assert base[base.index.year < 2016].isna().all().all()   # warm-up years not scored


# --------------------------------------------------------------------------- baskets
def test_basket_needs_two_members():
    d = pd.to_datetime(["2020-01-02"] * 3 + ["2020-01-03"])
    stocks = pd.DataFrame({"series": "X", "date": d, "ret": [1.0, 2.0, 3.0, 5.0],
                           "mkt_ret": 0.0, "ar": [1.0, 2.0, 3.0, 5.0]})
    b = dp.basket_panel(stocks).set_index("date")
    expected = 100 * np.log(np.mean(np.exp(np.array([1.0, 2.0, 3.0]) / 100)))
    assert b.loc["2020-01-02", "ret"] == pytest.approx(expected) and b.loc["2020-01-02", "n_members"] == 3
    assert np.isnan(b.loc["2020-01-03", "ret"]) and np.isnan(b.loc["2020-01-03", "ar"])


@pytest.mark.parametrize("ticker, market, bench", [
    ("NVDA", "US", "^GSPC"), ("SAP.DE", "Europe", "^STOXX"),
    ("1211.HK", "China", "^HSI"), ("600519.SS", "China", "510300.SS"), ("002371.SZ", "China", "510300.SS"),
])
def test_benchmarks(ticker, market, bench):
    assert dp.benchmark_for(ticker, market) == bench


def test_adjusted_close_preferred():
    df = pd.DataFrame({"close": [10.0, 11.0], "adj close": [9.0, 10.0]})
    assert dp.price_series(df).tolist() == [9.0, 10.0]


def test_full_panel_on_synthetic_prices():
    prices = build_prices.synthetic_prices(UNIVERSE, "2013-01-01", "2026-10-30")
    panel, stocks = dp.build_daily_panel(UNIVERSE, prices, "2016-01-04")
    assert panel["series"].nunique() == 25                    # 4 indices + 21 baskets
    assert panel["date"].min() >= pd.Timestamp("2016-01-04")
    assert panel["surprise"].notna().mean() > 0.95
    assert stocks["ticker"].nunique() == 63


# --------------------------------------------------------------------------- minute bars
def _bar(ts):
    return {"t": ts, "o": 1, "h": 1, "l": 1, "c": 1, "v": 100, "n": 5, "vw": 1}


def test_fetch_month_follows_pages_and_flags_session():
    pages = [
        {"bars": {"SPY": [_bar("2016-01-04T14:29:00Z"), _bar("2016-01-04T14:30:00Z")]},
         "next_page_token": "p2"},
        {"bars": {"SPY": [_bar("2016-01-04T20:59:00Z"), _bar("2016-01-04T21:00:00Z")]},
         "next_page_token": None},
    ]
    calls = []

    def fake_get(url, headers, params):
        calls.append(params.get("page_token"))
        return 200, pages[len(calls) - 1]

    limiter = mb.RateLimiter(per_minute=1000, sleep=lambda s: None)
    df = mb.fetch_month("SPY", pd.Period("2016-01", "M"), {}, fake_get, limiter)
    assert calls == [None, "p2"] and len(df) == 4
    # 09:29 and 16:00 New York are outside the session; 09:30 and 15:59 inside
    assert df["regular"].tolist() == [False, True, True, False]


def test_session_flag_handles_daylight_saving():
    df = mb.to_frame([_bar("2016-07-01T13:30:00Z"), _bar("2016-07-01T19:59:00Z")])   # EDT
    assert df["regular"].all()


def test_download_resumes_and_skips_finished_months(tmp_path):
    def fake_get(url, headers, params):
        return 200, {"bars": {"SPY": [_bar(params["start"])]}}

    limiter = mb.RateLimiter(per_minute=1000, sleep=lambda s: None)
    n1 = mb.download_symbol("SPY", "2016-01-04", "2016-03-31", {}, fake_get, limiter, tmp_path)
    n2 = mb.download_symbol("SPY", "2016-01-04", "2016-03-31", {}, fake_get, limiter, tmp_path)
    assert (n1, n2) == (3, 0)
    assert len(list((tmp_path / "SPY").glob("*.parquet"))) == 3


def test_rate_limiter_waits_when_full():
    t = [0.0]
    slept = []
    lim = mb.RateLimiter(per_minute=3, clock=lambda: t[0], sleep=lambda s: slept.append(s))
    for _ in range(4):
        lim.wait()
        t[0] += 1
    assert len(slept) == 1 and 56 < slept[0] < 58


def test_error_is_reported():
    limiter = mb.RateLimiter(per_minute=1000, sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="403"):
        mb.fetch_month("SPY", pd.Period("2016-01", "M"), {},
                       lambda u, h, p: (403, {"message": "subscription"}), limiter)


def test_basket_growth_matches_equal_weight_portfolio():
    """Two stocks, one doubles and one halves in a day: a 50/50 portfolio gains 25%."""
    d = pd.to_datetime(["2020-01-02", "2020-01-02"])
    stocks = pd.DataFrame({"series": "X", "date": d, "ret": [100 * np.log(2), 100 * np.log(0.5)],
                           "mkt_ret": 0.0, "ar": 0.0})
    b = dp.basket_panel(stocks)
    assert np.exp(b["ret"].iat[0] / 100) == pytest.approx(1.25)


def test_current_month_request_stops_before_the_delay_window():
    seen = {}

    def fake_get(url, headers, params):
        seen.update(params)
        return 200, {"bars": {"SPY": []}}

    limiter = mb.RateLimiter(per_minute=1000, sleep=lambda s: None)
    this_month = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")
    mb.fetch_month("SPY", this_month, {}, fake_get, limiter)
    end = pd.Timestamp(seen["end"])
    assert end <= pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=15)


def test_failure_in_current_month_does_not_stop_the_run(tmp_path):
    this_month = pd.Timestamp.now(tz="UTC").tz_localize(None).to_period("M")

    def fake_get(url, headers, params):
        if params["start"].startswith(str(this_month)):
            return 403, {"message": "subscription does not permit querying recent SIP data"}
        return 200, {"bars": {"SPY": [_bar(params["start"])]}}

    limiter = mb.RateLimiter(per_minute=1000, sleep=lambda s: None)
    start = str((this_month - 2).start_time.date())
    end = str(pd.Timestamp.now().date())
    n = mb.download_symbol("SPY", start, end, {}, fake_get, limiter, tmp_path)
    assert n == 2


def test_intraday_symbols_cover_all_us_members():
    syms = mb.intraday_symbols(UNIVERSE)
    us = UNIVERSE[(UNIVERSE["market"] == "US") & (UNIVERSE["role"] == "member")]["ticker"]
    assert set(us) <= set(syms) and "SPY" in syms and len(syms) == len(set(syms)) == 31
