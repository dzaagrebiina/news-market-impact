"""
Step 2 - news articles from the New York Times Archive API.

Why the NYT Archive API?
    * one request returns EVERY article of a month (13 requests cover a year);
    * exact publication timestamps, needed to match news to trading sessions;
    * editorial metadata for free: section, news desk, front-page flag
      (print_page / print_section) and subject tags;
    * free for non-commercial use with a developer key.
    Free alternatives such as the GDELT DOC API only return article lists for
    the most recent ~3 months, and NewsAPI's free tier only one month.

Raw monthly JSON files are cached in data/raw/nyt/ (git-ignored: NYT's terms
do not allow redistributing their data, so the repo ships code, not articles).
"""

from __future__ import annotations

import json
import os
import time
from datetime import date

import pandas as pd
import requests

import config


def months_between(start: date, end: date) -> list[tuple[int, int]]:
    """All (year, month) pairs from start's month to end's month inclusive."""
    periods = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    return [(p.year, p.month) for p in periods]


def load_articles(start: date, end: date, api_key: str | None = None,
                  refresh_current_month: bool = True) -> pd.DataFrame:
    """Download (or load from cache) every NYT article between start and end.

    Months already on disk are not downloaded again, except the latest month,
    which is still filling up (refresh_current_month=True). Each month is parsed
    straight away and only the needed fields are kept: a raw month is tens of MB
    of JSON, and holding 13 of them in memory at once is unnecessary.
    """
    api_key = api_key or os.environ.get("NYT_API_KEY")
    config.RAW_NEWS_DIR.mkdir(parents=True, exist_ok=True)
    months = months_between(start, end)
    frames: list[pd.DataFrame] = []
    last_call = 0.0

    for i, (year, month) in enumerate(months):
        path = config.RAW_NEWS_DIR / f"{year}-{month:02d}.json"
        is_latest = i == len(months) - 1
        if path.exists() and not (is_latest and refresh_current_month):
            print(f"[news] {year}-{month:02d}: cached")
        else:
            if not api_key:
                raise RuntimeError(
                    "NYT_API_KEY is not set. Get a free key at https://developer.nytimes.com "
                    "(enable the Archive API), then run: export NYT_API_KEY=<your key>"
                )
            wait = config.NYT_SECONDS_BETWEEN_CALLS - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            payload = _get_month(year, month, api_key)
            last_call = time.time()
            path.write_text(json.dumps(payload), encoding="utf-8")
            n = len(payload.get("response", {}).get("docs", []))
            print(f"[news] {year}-{month:02d}: downloaded {n} documents")

        payload = json.loads(path.read_text(encoding="utf-8"))
        frames.append(parse_docs(payload.get("response", {}).get("docs", [])))
        del payload

    articles = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not articles.empty:
        articles = articles.drop_duplicates(subset="id").sort_values("pub_time").reset_index(drop=True)
    return articles


def _get_month(year: int, month: int, api_key: str) -> dict:
    url = config.NYT_ARCHIVE_URL.format(year=year, month=month)
    for attempt in range(config.NYT_MAX_RETRIES):
        resp = requests.get(url, params={"api-key": api_key}, timeout=120)
        if resp.status_code == 429:                 # rate limited: back off and retry
            wait = 30 * (attempt + 1)
            print(f"[news] rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        if resp.status_code == 401:
            raise RuntimeError("NYT API rejected the key (401). Is the Archive API enabled for it?")
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError(f"NYT API still rate-limiting after {config.NYT_MAX_RETRIES} attempts")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _headline(doc: dict) -> str:
    h = doc.get("headline")
    if isinstance(h, dict):
        return h.get("main") or h.get("print_headline") or ""
    return h or ""


def _tags(doc: dict) -> str:
    """NYT subject/organisation/location tags joined into one string.

    Handles both the classic format [{"name": "subject", "value": "Interest Rates"}]
    and a plain list of strings.
    """
    values = []
    for kw in doc.get("keywords") or []:
        if isinstance(kw, dict):
            values.append(str(kw.get("value", "")))
        else:
            values.append(str(kw))
    return " | ".join(v for v in values if v)


def _is_front_page(doc: dict) -> bool:
    page = str(doc.get("print_page") or "").strip()
    section = str(doc.get("print_section") or "A").strip().upper()
    return page == "1" and section in {"A", "1", ""}


def parse_docs(docs: list[dict]) -> pd.DataFrame:
    """Turn raw NYT documents into a tidy article table (one row per article)."""
    rows = []
    for d in docs:
        rows.append({
            "id": d.get("_id") or d.get("uri") or d.get("web_url"),
            "pub_time": d.get("pub_date"),
            "headline": _headline(d),
            "abstract": d.get("abstract") or d.get("snippet") or d.get("lead_paragraph") or "",
            "tags": _tags(d),
            "section": d.get("section_name") or "",
            "news_desk": d.get("news_desk") or "",
            "material": d.get("type_of_material") or "",
            "document_type": d.get("document_type") or "",
            "front_page": _is_front_page(d),
            "url": d.get("web_url") or "",
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["pub_time"] = pd.to_datetime(df["pub_time"], utc=True, errors="coerce")
    df = df.dropna(subset=["pub_time"]).drop_duplicates(subset="id")
    return df.sort_values("pub_time").reset_index(drop=True)


def filter_relevant(df: pd.DataFrame) -> pd.DataFrame:
    """Keep news articles from sections that can plausibly move markets."""
    keep = (
        df["document_type"].str.lower().isin({"article", ""})
        & ~df["section"].isin(config.EXCLUDED_SECTIONS)
        & ~df["material"].isin(config.EXCLUDED_MATERIAL_TYPES)
        & (df["headline"].str.strip() != "")
    )
    return df[keep].reset_index(drop=True)
