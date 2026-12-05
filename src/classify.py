"""
Step 3 - classify each article into news categories.

Method: transparent, rule-based multi-label classification.
    For every category c and article a:

        score(a, c) = 2 * (# keyword hits in headline)
                    + 2 * (# keyword hits in NYT subject tags)
                    + 1 * (# keyword hits in abstract)

    The article belongs to c if score >= MIN_CATEGORY_SCORE (default 2).
    An article can belong to several categories ("US tariffs on Chinese chips"
    is trade policy AND geopolitics AND technology) - that is deliberate.

Why rules first?
    They are fast, fully explainable and easy to audit. The script also exports
    a random sample for hand-labelling so the classifier's precision/recall can be
    measured (see evaluate_against_labels). A transformer zero-shot classifier is
    the natural next upgrade and can be compared against the same hand labels.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config

_FLAGS = re.IGNORECASE
CATEGORY_REGEX = {
    cat: re.compile("|".join(f"(?:{p})" for p in patterns), _FLAGS)
    for cat, patterns in config.CATEGORIES.items()
}
MARKET_WRAP_REGEX = re.compile("|".join(f"(?:{p})" for p in config.MARKET_WRAP_PATTERNS), _FLAGS)


def _count(regex: re.Pattern, texts: pd.Series) -> np.ndarray:
    return texts.fillna("").map(lambda t: len(regex.findall(t))).to_numpy()


def flag_market_wrap(df: pd.DataFrame) -> pd.Series:
    """True for articles that report the market's own move (reverse causality)."""
    by_headline = df["headline"].fillna("").map(lambda t: bool(MARKET_WRAP_REGEX.search(t)))
    tags_lower = df["tags"].fillna("").str.lower()
    by_tag = tags_lower.map(
        lambda t: any(s in t.split(" | ") for s in config.MARKET_WRAP_NYT_SUBJECTS)
    )
    return by_headline | by_tag


def classify(df: pd.DataFrame) -> pd.DataFrame:
    """Add score_<cat> and is_<cat> columns plus a market_wrap flag."""
    out = df.copy()
    for cat, regex in CATEGORY_REGEX.items():
        score = (
            config.HEADLINE_WEIGHT * _count(regex, out["headline"])
            + config.TAG_WEIGHT * _count(regex, out["tags"])
            + config.ABSTRACT_WEIGHT * _count(regex, out["abstract"])
        )
        out[f"score_{cat}"] = score
        out[f"is_{cat}"] = score >= config.MIN_CATEGORY_SCORE
    out["market_wrap"] = flag_market_wrap(out)
    is_cols = [f"is_{c}" for c in config.CATEGORIES]
    out["n_categories"] = out[is_cols].sum(axis=1)
    return out


def category_summary(df: pd.DataFrame) -> pd.DataFrame:
    """How many articles fall into each category (after the market-wrap filter)."""
    base = df[~df["market_wrap"]] if config.EXCLUDE_MARKET_WRAP else df
    rows = []
    for cat in config.CATEGORIES:
        n = int(base[f"is_{cat}"].sum())
        rows.append({
            "category": cat,
            "label": config.CATEGORY_LABELS[cat],
            "articles": n,
            "share_of_articles_%": round(100 * n / max(len(base), 1), 1),
            "front_page_articles": int((base[f"is_{cat}"] & base["front_page"]).sum()),
        })
    summary = pd.DataFrame(rows).sort_values("articles", ascending=False)
    unclassified = int((base["n_categories"] == 0).sum())
    print(f"[classify] {len(base)} articles used, {unclassified} unclassified, "
          f"{int(df['market_wrap'].sum())} market-wrap articles flagged")
    return summary


# ---------------------------------------------------------------------------
# Validation against hand labels
# ---------------------------------------------------------------------------
def export_labelling_sample(df: pd.DataFrame, path, n: int = 200, seed: int = config.RANDOM_SEED) -> None:
    """Write a random sample to CSV with empty label columns to fill in by hand (1/0)."""
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    cols = ["id", "pub_time", "headline", "abstract"]
    out = sample[cols].copy()
    for cat in config.CATEGORIES:
        out[f"label_{cat}"] = ""
    out.to_csv(path, index=False)
    print(f"[classify] labelling sample written to {path}")


def evaluate_against_labels(classified: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Precision, recall and F1 per category against hand labels (columns label_<cat>)."""
    label_cols = [c for c in labels.columns if c.startswith("label_")]
    merged = labels[["id"] + label_cols].merge(classified, on="id", how="inner")
    rows = []
    for cat in config.CATEGORIES:
        col = f"label_{cat}"
        if col not in merged:
            continue
        truth = pd.to_numeric(merged[col], errors="coerce")
        mask = truth.notna()
        y = truth[mask].astype(int).to_numpy()
        p = merged.loc[mask, f"is_{cat}"].astype(int).to_numpy()
        tp = int(((p == 1) & (y == 1)).sum())
        fp = int(((p == 1) & (y == 0)).sum())
        fn = int(((p == 0) & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else np.nan
        recall = tp / (tp + fn) if tp + fn else np.nan
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall and not np.isnan(precision + recall) else np.nan)
        rows.append({"category": cat, "labelled": int(mask.sum()), "positives": int(y.sum()),
                     "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)
