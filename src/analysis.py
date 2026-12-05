"""
Step 5 - which news categories go with the biggest S&P 500 moves?

Two complementary methods, so the conclusion does not hinge on one model.

A) Multiple regression (main result)
       surprise_t = a + sum_c b_c * z_{c,t} + g * surprise_{t-1} + d * log(gap_days_t) + e_t

   * b_c = change in the day's surprise (in units of expected volatility) when
     coverage of category c is one standard deviation heavier than usual,
     HOLDING THE OTHER CATEGORIES FIXED. This matters because topics co-move
     (tariff days are also China days), so simple correlations double-count.
   * surprise_{t-1} soaks up leftover volatility clustering; log(gap_days)
     soaks up the extra news that accumulates over weekends and holidays.
   * Standard errors are Newey-West (HAC), robust to heteroskedasticity and
     autocorrelation, which daily return data always have.
   * 9 categories = 9 tests, so p-values are also Holm-adjusted.

B) News-shock day contrast (model-free check)
   For each category, compare the average surprise on its "shock days"
   (z >= 1.5, roughly its top 7% of coverage days) with all other days,
   with a bootstrap confidence interval and a Mann-Whitney test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests

import config

CATS = list(config.CATEGORIES)


def _design(data: pd.DataFrame, target: str) -> tuple[pd.Series, pd.DataFrame]:
    lag = "surprise_lag1" if target == "surprise" else f"{target}_lag1"
    cols = [f"z_{c}" for c in CATS] + [lag, "log_gap"]
    frame = data[[target] + cols].dropna()
    X = sm.add_constant(frame[cols], has_constant="add")
    return frame[target], X


def regress(data: pd.DataFrame, target: str = "surprise") -> tuple[pd.DataFrame, object]:
    """OLS with Newey-West standard errors. Returns (coefficient table, fitted model)."""
    y, X = _design(data, target)
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": config.HAC_MAXLAGS})
    ci = model.conf_int(alpha=0.05)
    rows = []
    for c in CATS:
        name = f"z_{c}"
        rows.append({
            "category": c,
            "label": config.CATEGORY_LABELS[c],
            "beta": model.params[name],
            "ci_low": ci.loc[name, 0],
            "ci_high": ci.loc[name, 1],
            "p_value": model.pvalues[name],
        })
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table["p_value"], method="holm")[1]
    table["significant_5%_holm"] = table["p_holm"] < 0.05
    table = table.sort_values("beta", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table, model


def shock_day_contrast(data: pd.DataFrame, target: str = "surprise",
                       seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in CATS:
        shock = data[f"z_{c}"] >= config.SHOCK_Z_THRESHOLD
        on, off = data.loc[shock, target].dropna(), data.loc[~shock, target].dropna()
        row = {"category": c, "label": config.CATEGORY_LABELS[c], "shock_days": int(len(on))}
        if len(on) < config.MIN_SHOCK_DAYS:
            row.update(mean_shock=np.nan, mean_other=np.nan, difference=np.nan,
                       ci_low=np.nan, ci_high=np.nan, p_mannwhitney=np.nan)
        else:
            diff = on.mean() - off.mean()
            boots = np.array([
                rng.choice(on.to_numpy(), len(on)).mean() - rng.choice(off.to_numpy(), len(off)).mean()
                for _ in range(config.N_BOOTSTRAP)
            ])
            row.update(
                mean_shock=on.mean(), mean_other=off.mean(), difference=diff,
                ci_low=np.percentile(boots, 2.5), ci_high=np.percentile(boots, 97.5),
                p_mannwhitney=stats.mannwhitneyu(on, off, alternative="two-sided").pvalue,
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("difference", ascending=False, na_position="last") \
                             .reset_index(drop=True)


def dominant_category(data: pd.DataFrame, min_z: float = 1.0) -> pd.Series:
    """Category with the most unusual coverage each day (None if nothing stands out)."""
    z = data[[f"z_{c}" for c in CATS]]
    best = z.idxmax(axis=1).str.removeprefix("z_")
    return best.where(z.max(axis=1) >= min_z)


def top_move_days(data: pd.DataFrame, articles: pd.DataFrame,
                  n: int = config.TOP_MOVE_DAYS) -> pd.DataFrame:
    """Largest surprise days with the dominant topic and the headlines behind it."""
    days = data.nlargest(n, "surprise").copy()
    days["dominant"] = dominant_category(data).reindex(days.index)
    arts = articles[~articles["market_wrap"]]
    rows = []
    for day, r in days.iterrows():
        todays = arts[arts["trading_day"] == day].copy()
        if isinstance(r["dominant"], str):
            todays = todays[todays[f"is_{r['dominant']}"]]
        else:
            todays = todays[todays["n_categories"] > 0]
        todays = todays.sort_values(["front_page", "n_categories"], ascending=False)
        rows.append({
            "date": day.date(),
            "return_%": round(r["ret"], 2),
            "surprise": round(r["surprise"], 2),
            "dominant_category": config.CATEGORY_LABELS.get(r["dominant"], "mixed / none"),
            "example_headlines": " || ".join(todays["headline"].head(3)),
        })
    return pd.DataFrame(rows)


def robustness_table(variants: dict[str, tuple[pd.DataFrame, str]]) -> pd.DataFrame:
    """Re-estimate the regression under alternative choices and line up the betas.

    variants: {name: (daily data, target column)}
    """
    out = None
    for name, (data, target) in variants.items():
        table, _ = regress(data, target)
        col = table.set_index("category")["beta"].rename(name)
        out = col.to_frame() if out is None else out.join(col)
    out.insert(0, "label", [config.CATEGORY_LABELS[c] for c in out.index])
    first = list(variants)[0]
    return out.sort_values(first, ascending=False)


def rank_agreement(robust: pd.DataFrame) -> pd.Series:
    """Spearman rank correlation of each variant's ranking with the main specification."""
    cols = [c for c in robust.columns if c != "label"]
    main = robust[cols[0]]
    return pd.Series({c: stats.spearmanr(main, robust[c]).statistic for c in cols[1:]},
                     name="spearman_vs_main")
