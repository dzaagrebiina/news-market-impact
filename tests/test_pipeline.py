"""Unit tests and a planted-effect test. Run with:  python -m pytest -q"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src import analysis, classify, features, news, prices, synthetic  # noqa: E402


# --------------------------------------------------------------------------- timing
def test_news_is_matched_to_the_next_close():
    days = pd.DatetimeIndex(["2026-10-23", "2026-10-26", "2026-10-27"])  # Fri, Mon, Tue
    arts = pd.DataFrame({"pub_time": pd.to_datetime([
        "2026-10-23 15:59", "2026-10-23 16:00",   # Fri before / exactly at the close
        "2026-10-24 12:00",                         # Saturday
        "2026-10-26 09:30", "2026-10-26 17:00",     # Mon open / after the close
        "2026-10-27 18:00",                         # after the last close in the data
    ]).tz_localize(config.MARKET_TZ).tz_convert("UTC")})
    out = features.assign_trading_day(arts, days)
    assert [d.strftime("%a") for d in out["trading_day"]] == ["Fri", "Mon", "Mon", "Mon", "Tue"]


# --------------------------------------------------------------------------- classifier
def _one(headline, abstract="", tags=""):
    df = pd.DataFrame({"headline": [headline], "abstract": [abstract], "tags": [tags]})
    return classify.classify(df).iloc[0]


@pytest.mark.parametrize("headline, expected", [
    ("Fed Holds Interest Rates Steady", "monetary_policy"),
    ("Inflation Picks Up Again in September", "macro_data"),
    ("New Tariffs on European Cars Take Effect", "trade_policy"),
    ("Missile Strikes Hit Kyiv as Talks Stall", "geopolitics"),
    ("Senate Passes Budget Bill to Avert Shutdown", "us_politics"),
    ("Nvidia Unveils Faster A.I. Chips", "tech_innovation"),
    ("Oil Prices Jump After OPEC Cuts Output", "energy_commodities"),
    ("Hurricane Forces Evacuations Along the Coast", "climate_sustainability"),
    ("Merger Creates the Largest Regional Bank", "corporate"),
])
def test_headlines_land_in_the_right_category(headline, expected):
    assert _one(headline)[f"is_{expected}"]


def test_false_friends_are_not_matched():
    assert not _one("Voters Are Fed Up With Prices")["is_monetary_policy"]          # 'fed' lowercase
    assert not _one("The Trade War Enters Its Second Year")["is_geopolitics"]        # 'trade war'
    assert _one("The Trade War Enters Its Second Year")["is_trade_policy"]
    assert not _one("She Said the Plan Would Fail")["is_tech_innovation"]            # 'AI' inside 'said'


def test_market_wrap_flag():
    assert _one("Stocks Tumble as Oil Prices Jump")["market_wrap"]
    assert _one("Shares Slide", tags="Stocks and Bonds | Oil (Petroleum)")["market_wrap"]
    assert not _one("Labor Market Cools as Hiring Slows")["market_wrap"]


# --------------------------------------------------------------------------- parsing
def test_parse_docs_handles_both_keyword_formats_and_front_page():
    docs = [
        {"_id": "a", "pub_date": "2026-10-01T14:00:00+0000", "headline": {"main": "Fed Cuts Rates"},
         "abstract": "x", "keywords": [{"name": "subject", "value": "Interest Rates"}],
         "section_name": "Business", "type_of_material": "News", "document_type": "article",
         "print_page": "1", "print_section": "A"},
        {"_id": "b", "pub_date": "2026-10-01T15:00:00Z", "headline": "War Film Review",
         "keywords": ["Movies"], "section_name": "Movies", "type_of_material": "Review",
         "document_type": "article", "print_page": 12},
    ]
    df = news.parse_docs(docs)
    assert list(df["headline"]) == ["Fed Cuts Rates", "War Film Review"]
    assert df.loc[0, "tags"] == "Interest Rates" and df.loc[0, "front_page"]
    assert not df.loc[1, "front_page"]
    kept = news.filter_relevant(df)
    assert list(kept["id"]) == ["a"]


# --------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def demo_run():
    end = pd.Timestamp("2026-10-27")
    start = end - pd.DateOffset(months=12)
    px, raw = synthetic.make_demo(start - pd.DateOffset(years=3), start, end)
    px = prices.add_returns(px)
    px, _ = prices.add_garch_surprise(px, start)
    arts = classify.classify(news.filter_relevant(raw))
    arts = features.assign_trading_day(arts, px.index)
    arts = arts[arts["trading_day"] >= start]
    return px, arts, start


def test_planted_effects_are_recovered(demo_run):
    px, arts, start = demo_run
    data = features.build_daily_dataset(px, arts, start)
    table, _ = analysis.regress(data)
    top_two = set(table.head(2)["category"])
    assert top_two == {"geopolitics", "trade_policy"}
    assert table.set_index("category").loc["geopolitics", "significant_5%_holm"]


def test_excluding_market_wraps_removes_reverse_causality(demo_run):
    px, arts, start = demo_run
    clean = features.build_daily_dataset(px, arts, start, exclude_market_wrap=True)
    dirty = features.build_daily_dataset(px, arts, start, exclude_market_wrap=False)
    beta_clean = analysis.regress(clean)[0].set_index("category").loc["energy_commodities", "beta"]
    beta_dirty = analysis.regress(dirty)[0].set_index("category").loc["energy_commodities", "beta"]
    assert beta_dirty > beta_clean + 0.1
