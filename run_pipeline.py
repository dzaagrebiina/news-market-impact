"""
Run the whole study end to end.

    python run_pipeline.py                 # real data: last 12 months up to today
    python run_pipeline.py --end-date 2026-10-27 --months 12
    python run_pipeline.py --demo          # synthetic data with a known answer, no API key
    python run_pipeline.py --label-sample  # also export 200 articles to hand-label

Outputs
    data/processed/   article-level and day-level datasets (git-ignored)
    results/tables/   CSV tables
    results/figures/  PNG charts
    results/summary.md  auto-generated results summary
(--demo writes to results/demo/ and data/processed/demo/ instead.)
"""

from __future__ import annotations

import argparse
from datetime import date

import pandas as pd

import config
from src import analysis, classify, features, news, plots, prices, synthetic


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Which news categories move the S&P 500 the most?")
    p.add_argument("--end-date", type=str, default=None, help="last date of the window (YYYY-MM-DD)")
    p.add_argument("--months", type=int, default=config.ANALYSIS_MONTHS)
    p.add_argument("--demo", action="store_true", help="use synthetic data (no downloads)")
    p.add_argument("--no-refresh", action="store_true",
                   help="do not re-download the latest (incomplete) news month")
    p.add_argument("--label-sample", action="store_true",
                   help="export a random sample of articles for hand-labelling")
    return p.parse_args()


def md_table(df: pd.DataFrame, digits: int = 3) -> str:
    """Minimal Markdown table writer (avoids an extra dependency)."""
    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else f"{v:.{digits}f}"
        return str(v)
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main() -> None:
    args = parse_args()
    end = pd.Timestamp(args.end_date) if args.end_date else pd.Timestamp(date.today())
    analysis_start = (end - pd.DateOffset(months=args.months)).normalize()
    price_start = analysis_start - pd.DateOffset(years=config.GARCH_BURNIN_YEARS)

    if args.demo:
        config.FIGURES_DIR = config.ROOT / "results" / "demo" / "figures"
        config.TABLES_DIR = config.ROOT / "results" / "demo" / "tables"
        config.PROCESSED_DIR = config.ROOT / "data" / "processed" / "demo"
    for d in (config.FIGURES_DIR, config.TABLES_DIR, config.PROCESSED_DIR):
        d.mkdir(parents=True, exist_ok=True)
    summary_path = config.TABLES_DIR.parent / "summary.md"

    # 1. Prices and news --------------------------------------------------------
    if args.demo:
        px, raw_articles = synthetic.make_demo(price_start, analysis_start, end)
        print(f"[demo] {len(px)} synthetic trading days, {len(raw_articles)} synthetic articles")
    else:
        px = prices.download_prices(price_start.date(), end.date())
        raw_articles = news.load_articles(analysis_start.date(), end.date(),
                                          refresh_current_month=not args.no_refresh)
        print(f"[news] {len(raw_articles)} NYT documents loaded")
    print(f"[prices] {px.index.min().date()} .. {px.index.max().date()} ({len(px)} days)")

    # 2. Returns and volatility-adjusted surprise -----------------------------------
    px = prices.add_returns(px)
    px, garch_params = prices.add_garch_surprise(px, analysis_start)
    print("[prices] GARCH(1,1) parameters (fitted on pre-window data):\n"
          + garch_params.round(4).to_string())

    # 3. Filter, classify and time-align the news ----------------------------------
    articles = news.filter_relevant(raw_articles)
    articles = classify.classify(articles)
    articles = features.assign_trading_day(articles, px.index)
    articles = articles[articles["trading_day"] >= analysis_start].reset_index(drop=True)
    cat_summary = classify.category_summary(articles)

    # 4. Daily dataset ----------------------------------------------------------------
    data = features.build_daily_dataset(px, articles, analysis_start)
    last_day = data.index.max()
    period = f"{analysis_start:%d %b %Y} - {last_day:%d %b %Y}"
    print(f"[data] {len(data)} trading days in the analysis window ({period})")

    articles.to_csv(config.PROCESSED_DIR / "articles_classified.csv.gz", index=False)
    data.to_csv(config.PROCESSED_DIR / "daily_dataset.csv")

    # 5. Analysis -------------------------------------------------------------------
    reg_table, model = analysis.regress(data, "surprise")
    contrast = analysis.shock_day_contrast(data, "surprise")
    top = analysis.top_move_days(data, articles)

    variants = {
        "main: surprise, front-page weighted": (data, "surprise"),
        "raw |return|": (data, "abs_ret"),
        "no front-page weighting": (
            features.build_daily_dataset(px, articles, analysis_start, use_front_page_weight=False),
            "surprise"),
        "market-wrap articles included": (
            features.build_daily_dataset(px, articles, analysis_start, exclude_market_wrap=False),
            "surprise"),
    }
    robust = analysis.robustness_table(variants)
    agreement = analysis.rank_agreement(robust)

    reg_table.to_csv(config.TABLES_DIR / "regression_results.csv", index=False)
    contrast.to_csv(config.TABLES_DIR / "shock_day_contrast.csv", index=False)
    top.to_csv(config.TABLES_DIR / "top_move_days.csv", index=False)
    robust.to_csv(config.TABLES_DIR / "robustness.csv")
    cat_summary.to_csv(config.TABLES_DIR / "category_counts.csv", index=False)
    (config.TABLES_DIR / "regression_full_output.txt").write_text(str(model.summary()))

    # 6. Figures --------------------------------------------------------------------
    plots.coefficient_plot(reg_table, period)
    plots.shock_day_plot(contrast, period)
    plots.surprise_timeline(data, top, period)
    plots.coverage_heatmap(data, period)

    # 7. Optional: classifier validation ------------------------------------------------
    labels_path = config.ROOT / "data" / "labels" / "manual_labels.csv"
    if args.label_sample:
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        classify.export_labelling_sample(articles, labels_path.with_name("to_label.csv"))
    validation_md = ""
    if labels_path.exists() and not args.demo:
        val = classify.evaluate_against_labels(articles, pd.read_csv(labels_path))
        val.to_csv(config.TABLES_DIR / "classifier_validation.csv", index=False)
        validation_md = "\n## Classifier validation (hand-labelled sample)\n\n" + md_table(val) + "\n"

    # 8. Summary --------------------------------------------------------------------------
    best = reg_table.iloc[0]
    lines = [
        f"# Results{' (DEMO - synthetic data)' if args.demo else ''}",
        "",
        f"Window: **{period}**, {len(data)} trading days, "
        f"{len(articles)} articles ({int(articles['market_wrap'].sum())} market-wrap articles excluded "
        f"from counts). Regression R^2 = {model.rsquared:.3f}, N = {int(model.nobs)}.",
        "",
        f"Largest association: **{best['label']}** - one standard deviation more coverage goes with a move "
        f"{best['beta']:.2f}x expected volatility larger "
        f"(95% CI {best['ci_low']:.2f} to {best['ci_high']:.2f}, Holm-adjusted p = {best['p_holm']:.3f}).",
        "",
        "## 1. Regression ranking (main result)",
        "",
        md_table(reg_table[["rank", "label", "beta", "ci_low", "ci_high", "p_value", "p_holm"]]),
        "",
        "![coefficients](figures/regression_coefficients.png)",
        "",
        "## 2. News-shock days vs other days",
        "",
        md_table(contrast[["label", "shock_days", "mean_shock", "mean_other", "difference",
                           "ci_low", "ci_high", "p_mannwhitney"]]),
        "",
        "![shock days](figures/shock_day_contrast.png)",
        "",
        "## 3. Biggest surprise days and the news behind them",
        "",
        md_table(top),
        "",
        "![timeline](figures/surprise_timeline.png)",
        "",
        "## 4. Robustness (betas under alternative choices)",
        "",
        md_table(robust.reset_index()),
        "",
        "Spearman rank correlation with the main ranking: "
        + ", ".join(f"{k}: {v:.2f}" for k, v in agreement.items()),
        "",
        "## 5. Coverage by category",
        "",
        md_table(cat_summary),
        "",
        "![coverage](figures/coverage_heatmap.png)",
        validation_md,
    ]
    summary_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nDone. Summary: {summary_path.relative_to(config.ROOT)}")
    print(reg_table[["rank", "label", "beta", "ci_low", "ci_high", "p_holm"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
