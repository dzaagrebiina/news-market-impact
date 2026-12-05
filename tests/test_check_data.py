"""Offline tests for check_data.py (no network): fake price series with known problems."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_data  # noqa: E402

START, END = "2016-01-04", "2026-10-30"


def _series(first: str, last: str = END, drop: tuple[str, str] | None = None) -> pd.DataFrame:
    idx = pd.bdate_range(first, last)
    if drop:
        idx = idx[(idx < drop[0]) | (idx > drop[1])]
    close = 100 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, len(idx))))
    return pd.DataFrame({"close": close}, index=pd.DatetimeIndex(idx, name="date"))


FAKE = {
    "GOOD": _series("2015-12-01"),
    "LATE": _series("2020-07-20"),                                   # listed in 2020
    "SUSP": _series("2015-12-01", drop=("2019-03-01", "2019-04-15")),  # 6-week suspension
}


def fake_fetch(ticker, start, end):
    if ticker == "BOOM":
        raise ConnectionError("simulated network failure")
    return FAKE.get(ticker, pd.DataFrame())


def _universe():
    return pd.DataFrame({
        "series": ["A", "A", "B", "B", "C"], "market": ["US"] * 5, "sector": ["x"] * 5,
        "ticker": ["GOOD", "LATE", "SUSP", "NONE", "BOOM"],
        "name": ["Good", "Late", "Susp", "None", "Boom"], "role": ["member"] * 5,
    })


def test_statuses(tmp_path, monkeypatch):
    monkeypatch.setattr(check_data, "CACHE_DIR", tmp_path / "cache")
    cov = check_data.check_prices(_universe(), START, END, fake_fetch, pause=0)
    status = dict(zip(cov["ticker"], cov["status"]))
    assert status == {"GOOD": "OK", "LATE": "LATE_START", "SUSP": "GAPS",
                      "NONE": "NO_DATA", "BOOM": "NO_DATA"}
    good = cov.set_index("ticker").loc["GOOD"]
    assert good["coverage_%"] == 100.0 and good["max_gap_days"] == 3      # weekends only
    assert "ConnectionError" in cov.set_index("ticker").loc["BOOM", "error"]


def test_cache_is_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(check_data, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def counting_fetch(t, s, e):
        calls.append(t)
        return FAKE["GOOD"]

    check_data.load_prices("^GSPC", START, END, counting_fetch)
    check_data.load_prices("^GSPC", START, END, counting_fetch)
    assert calls == ["^GSPC"]
    assert (tmp_path / "cache" / "IDX_GSPC.csv.gz").exists()


def test_basket_summary_and_report(tmp_path, monkeypatch):
    monkeypatch.setattr(check_data, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(check_data, "OUT_DIR", tmp_path / "out")
    cov = check_data.check_prices(_universe(), START, END, fake_fetch, pause=0)
    baskets = check_data.basket_summary(cov).set_index("series")
    assert baskets.loc["A", "passed"] == 1 and baskets.loc["A", "failed"] == "LATE (LATE_START)"
    assert not baskets["basket_ok"].any()
    alpaca = {"News API (all symbols)": {"http": 200, "articles_first_page": 50}}
    path = check_data.write_report(cov, baskets.reset_index(), alpaca, START, END)
    text = path.read_text()
    assert "LATE_START" in text and "News API" in text


def test_alpaca_parsing(monkeypatch):
    def fake_get(url, headers, params):
        if "news" in url:
            return 200, {"news": [{"created_at": "2016-01-04T13:05:11Z", "headline": "Test",
                                   "symbols": ["NVDA"]}], "next_page_token": "abc"}
        if params["feed"] == "sip":
            return 200, {"bars": {"SPY": [{"t": "2016-01-04T14:30:00Z"}] * 390}}
        return 403, {"message": "subscription does not permit"}

    monkeypatch.setattr(check_data, "_get", fake_get)
    news = check_data.check_alpaca_news({})
    assert news["NVDA only"]["first_created_at"].startswith("2016")
    bars = check_data.check_alpaca_minute_bars({})
    assert bars["sip"]["bars"] == 390 and bars["iex"]["http"] == 403


def test_exchange_calendar_clears_market_holidays():
    """Mainland tickers share long holiday gaps; a real suspension still fails."""
    rows = []
    for tk, n, gap in [("A.SS", 2631, 11), ("B.SZ", 2631, 11), ("C.SS", 2631, 11),
                       ("D.SS", 2400, 45), ("NVDA", 2728, 4), ("AMD", 2728, 4), ("AVGO", 2728, 4)]:
        status = "OK" if gap <= 10 and n > 2650 else "GAPS"
        rows.append({"ticker": tk, "n_days": n, "max_gap_days": gap, "status": status})
    out = check_data.apply_exchange_calendar(pd.DataFrame(rows)).set_index("ticker")["status"]
    assert out[["A.SS", "B.SZ", "C.SS"]].eq("OK").all()
    assert out["D.SS"] == "GAPS"
    assert out[["NVDA", "AMD", "AVGO"]].eq("OK").all()
