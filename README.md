# What moves markets? A cross-market news impact study

**Research question:** how much of the movement in US, European and Chinese equity sectors can be traced to identifiable news, which kinds of news matter most, and how does their impact travel between the three markets?

The study covers **7 sectors × 3 markets over 10 years (2016–2026)**: AI chips, software, defence, autos/EV, energy, banks and consumer staples (a control sector that should react least to news), in the US, Europe and China.

## Project status

| Stage | Status |
|---|---|
| Pilot: 12-month S&P 500 study with NYT news and 9 news categories | ✅ Done |
| Universe and data-quality checks: 77 securities, 2016–2026 | ✅ Done, on real data |
| Daily prices panel: abnormal returns and GARCH-based "surprise" | ✅ Done, on real data |
| US one-minute price data: 31 symbols, 31.8 million bars | ✅ Done, on real data |
| News pipeline: NYT + Guardian headlines grouped into events with sentence embeddings | 🔄 In progress |
| Fine-grained news classifier: fine-tuned transformer vs keyword and TF-IDF baselines | 🔄 In progress |
| Intraday attribution: jump detection and share of daily variance after news | 📋 Planned |
| Reaction-size model: LightGBM with SHAP explanations, time-based validation | 📋 Planned |

This repository holds the finished stages; later stages are added as they are completed and validated.

## Results so far

![Sector baskets by market](results/prices/cumulative_returns.png)

### The surprise measure finds real news, without seeing any news

Each day's move is measured against the volatility a GARCH(1,1) model expected that morning (*surprise*). The largest surprises, found from prices alone, line up with well-known events:

| Series | Day | Basket move | Surprise | News that day |
|---|---|---|---|---|
| Europe defence | 28 Feb 2022 | +14.5% | 8.9 | Germany's "Zeitenwende" pledge to raise defence spending after the invasion of Ukraine |
| US defence | 9 Oct 2023 | +9.2% | 9.6 | First trading day after the 7 October attack on Israel |
| Europe banks | 24 Jun 2016 | −13.8% | 7.2 | Brexit referendum result |
| US / Europe banks | 9 Nov 2020 | +12.3% / +14.8% | 6.6 / 6.1 | Pfizer vaccine announcement |
| US chips | 27 Jan 2025 | −14.6% | 7.5 | DeepSeek's low-cost AI model |
| US chips | 25 May 2023 | +13.3% | 7.6 | Nvidia's AI-driven earnings forecast |
| Europe chips | 15 Oct 2024 | −11.1% | 6.1 | ASML results released early by mistake |
| Europe energy | 9 Mar 2020 | −19.7% | 11.4 | Saudi–Russia oil price war |
| US software | 30 May 2024 | −10.0% | 11.8 | Salesforce earnings miss |

Why surprise rather than the raw move: STOXX 600 fell 12.2% on 12 March 2020 but scores only 4.0, because the model already expected huge swings that week; its 3.7% fall on 26 November 2021 (the Omicron news) scores 5.8.

### Sanity checks

- **Betas are plausible:** US chips 1.80, US defence 0.56, US staples 0.42 (defensive sectors move less than the market).
- **The control sector behaves as expected:** consumer staples have the lowest abnormal-return volatility, 13.5% a year in both the US and Europe.
- **Coverage:** every stock has prices for the whole period; all 31 US symbols have minute data for 2,727–2,728 trading days.

Full tables: [`results/prices/series_summary.csv`](results/prices/series_summary.csv), [`top_surprise_days.csv`](results/prices/top_surprise_days.csv), [`minute_coverage.csv`](results/prices/minute_coverage.csv).

## Method

**Universe** ([`data/universe.csv`](data/universe.csv)). 63 stocks in 21 equal-weighted baskets (3 per sector per market), the S&P 500, STOXX Europe 600, Hang Seng and CSI 300 (via its ETF, because Yahoo has no index history), and 10 US-listed ETFs. Only firms with prices for the whole period are included, so basket membership never changes.

**Data checks** ([`check_data.py`](check_data.py)). Each ticker's coverage is compared with the other tickers on its own exchange, so a week-long Chinese New Year closure is not mistaken for a trading suspension, while a real suspension still fails.

**Abnormal returns** ([`src/daily_panel.py`](src/daily_panel.py)). For each stock, against its home index (S&P 500, STOXX 600, Hang Seng or CSI 300):

```
AR(i,t) = r(i,t) − (α(i,t) + β(i,t) · r(m,t))
```

α and β come from a rolling 250-day regression ending the day before, so a day's news never enters its own benchmark. Basket returns average the members' simple returns (an equal-weighted portfolio rebalanced daily).

**Surprise.** A GARCH(1,1) model with Student-t errors on each basket's abnormal return, refitted every January on all earlier years only (2013–2015 are warm-up years):

```
σ²(t) = ω + a · e²(t−1) + b · σ²(t−1),    surprise(t) = |AR(t) − μ| / σ(t)
```

**Minute data** ([`src/minute_bars.py`](src/minute_bars.py)). One-minute bars from the Alpaca market-data API for the US basket stocks and ETFs, downloaded month by month with rate limiting and resumable storage. The free plan does not serve the most recent 15 minutes, so requests stop before that.

**No look-ahead, tested.** Automated tests change future prices and confirm that past abnormal returns and surprises do not change, recover a planted beta from synthetic data, and check basket arithmetic, calendars and the downloader (40 tests).

## Pilot study

The project started as a 12-month study of the S&P 500 ([`run_pipeline.py`](run_pipeline.py)): New York Times articles classified into 9 news categories with keyword rules, matched to the next 16:00 New York close, and related to GARCH surprise with a regression (Newey-West errors, Holm correction). It showed why the simple approach is not enough: many stories break on the same day, big moves cluster in volatile periods, and some articles exist only because prices already moved. Those lessons shaped the current design.

## How to run

```bash
git clone https://github.com/dzaagrebiina/news-market-impact.git
cd news-market-impact
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                # 40 tests

python check_data.py               # coverage report for every ticker
python build_prices.py             # daily panel, summary tables, chart
python build_prices.py --minute    # also US minute bars (needs free Alpaca API keys)
python build_prices.py --demo      # synthetic prices, no internet
python run_pipeline.py --demo      # pilot study on synthetic data
```

For minute data, create a free Alpaca account and set `ALPACA_API_KEY_ID` and `ALPACA_API_SECRET_KEY`. The pilot's real-data run needs a free NYT Archive API key in `NYT_API_KEY`.

## Project structure

```
├── check_data.py          data-coverage check for the whole universe
├── build_prices.py        daily panel, summaries, chart, minute download
├── run_pipeline.py        pilot study (12 months, S&P 500)
├── config.py              pilot settings and keyword lists
├── data/universe.csv      the 77 securities, their sector, market and role
├── src/
│   ├── daily_panel.py     returns, market model, baskets, GARCH surprise
│   ├── minute_bars.py     Alpaca one-minute bars
│   └── prices.py, news.py, classify.py, features.py, analysis.py, plots.py, synthetic.py   (pilot)
├── tests/                 40 automated tests
└── results/prices/        summary tables and chart from the real data
```

## Next steps

1. **News events:** headlines from the New York Times and the Guardian (2016–2026), with articles written in reaction to price moves filtered out, grouped into events with the sentence-embedding model all-MiniLM-L6-v2 and matched to trading sessions in four markets.
2. **Classifier:** nine labels per event (actor, target, sectors, event type, direction, stage and more) from a written codebook; a fine-tuned transformer compared with keyword and TF-IDF baselines by F1 score.
3. **Attribution and prediction:** Lee–Mykland jump tests on minute data, the share of daily variance falling in news windows (with an explicit "no identifiable news" share), cross-market reactions and a placebo test, and a LightGBM model of reaction size with SHAP explanations.

## Data, limitations and licence

- Price data comes from Yahoo Finance (via `yfinance`) and Alpaca; raw data is not stored in this repository. Only derived summary tables are included.
- Results are associations, not proof of causation, and minute-level analysis is limited to US-listed securities.
- Code released under the MIT licence.
