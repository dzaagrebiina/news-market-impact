"""
Step 2 of the expanded study - daily prices panel for 3 markets x 7 sectors.

For every trading day from 2016 it produces, per series (4 indices + 21 sector baskets):

    ret        equal-weighted daily log return of the basket, % (local currency)
    ar         abnormal return: the part of the move not explained by the home market
    sigma      volatility expected for that day by a GARCH(1,1) model, %
    surprise   |ar - mu| / sigma  ->  "how unusual was today, given what was expected"

How each piece works
--------------------
1. Returns. 100 * ln(P_t / P_{t-1}) on adjusted close (dividends and splits
   included), on each stock's OWN trading days. No forward-filling: a Hong Kong
   holiday is a missing day, not a fake 0% return.

2. Abnormal return per stock (market model), against its home index:
       US -> S&P 500, Europe -> STOXX 600, Hong Kong -> Hang Seng, Shanghai/Shenzhen -> CSI 300

       AR_{i,t} = r_{i,t} - (alpha_{i,t} + beta_{i,t} * r_{m,t})

   alpha and beta come from a rolling OLS over the previous 250 trading days,
   ending YESTERDAY (shifted by one day), so today's news never enters its own
   benchmark. beta = cov(r_i, r_m) / var(r_m); alpha = mean(r_i) - beta * mean(r_m).

3. Basket = equal-weighted portfolio (simple returns averaged, then logged) and the
   mean of its members' abnormal returns on
   each day; a day needs at least 2 of the 3 members, otherwise it is missing.
   Abnormal returns are computed per stock first, then averaged, because the
   members of one Chinese basket can trade on different exchanges.

4. GARCH(1,1) with Student-t errors on each series' abnormal return:
       e_t = sigma_t z_t,   sigma_t^2 = omega + a e_{t-1}^2 + b sigma_{t-1}^2
   Refitted once a year on ALL data before that year (expanding window), then
   applied with fixed parameters through the year. 2013-2015 are warm-up years:
   the first fit uses them and they are not part of the analysis.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from arch import arch_model

BETA_WINDOW = 250
BETA_MIN_OBS = 120
MIN_MEMBERS = 2
GARCH_MIN_OBS = 500          # at least ~2 years of data before the first fit

INDEX_FOR = {"US": "^GSPC", "Europe": "^STOXX", "HK": "^HSI", "CN_A": "510300.SS"}


# ---------------------------------------------------------------------------
# Returns and benchmarks
# ---------------------------------------------------------------------------
def benchmark_for(ticker: str, market: str) -> str:
    """Home index ticker for a stock."""
    if market == "US":
        return INDEX_FOR["US"]
    if market == "Europe":
        return INDEX_FOR["Europe"]
    if ticker.endswith(".HK"):
        return INDEX_FOR["HK"]
    return INDEX_FOR["CN_A"]          # .SS and .SZ


def price_series(df: pd.DataFrame) -> pd.Series:
    """Adjusted close if available (includes dividends), otherwise close."""
    for col in ("adj close", "adj_close", "close"):
        if col in df.columns and df[col].notna().any():
            s = df[col].astype(float)
            return s[s > 0].dropna()
    raise ValueError("no close column")


def log_returns(prices: pd.Series) -> pd.Series:
    """Percentage log returns on the series' own trading days."""
    p = prices.sort_index()
    p = p[~p.index.duplicated(keep="last")]
    return (100 * np.log(p / p.shift(1))).dropna()


def market_model(stock_ret: pd.Series, mkt_ret: pd.Series,
                 window: int = BETA_WINDOW, min_obs: int = BETA_MIN_OBS) -> pd.DataFrame:
    """Rolling alpha/beta estimated up to t-1, abnormal return at t.

    Returns a DataFrame indexed by the stock's trading days with
    columns ret, mkt_ret, alpha, beta, ar.
    """
    df = pd.DataFrame({"ret": stock_ret}).join(mkt_ret.rename("mkt_ret"), how="left")
    both = df.dropna()
    roll = both.rolling(window, min_periods=min_obs)
    mean_r, mean_m = roll["ret"].mean(), roll["mkt_ret"].mean()
    cov = roll["ret"].cov(both["mkt_ret"])
    var = roll["mkt_ret"].var()
    beta = (cov / var).shift(1)                  # yesterday's estimate
    alpha = (mean_r - (cov / var) * mean_m).shift(1)
    df["alpha"] = alpha.reindex(df.index)
    df["beta"] = beta.reindex(df.index)
    df["ar"] = df["ret"] - (df["alpha"] + df["beta"] * df["mkt_ret"])
    return df


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------
def garch_surprise(x: pd.Series, first_year: int | None = None) -> pd.DataFrame:
    """Expanding-window GARCH(1,1)-t, refitted every 1 January.

    Returns columns sigma (expected volatility) and surprise (|resid| / sigma) for
    every year that has at least GARCH_MIN_OBS observations before it.
    """
    x = x.dropna()
    out = pd.DataFrame(index=x.index, columns=["sigma", "surprise"], dtype=float)
    years = sorted(set(x.index.year))
    if first_year is not None:
        years = [y for y in years if y >= first_year]
    spec = dict(mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    params = None
    for y in years:
        train = x[x.index < pd.Timestamp(y, 1, 1)]
        if len(train) < GARCH_MIN_OBS:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = arch_model(train, **spec).fit(disp="off")
                if res.convergence_flag == 0:
                    params = res.params
            except Exception:
                pass                              # keep last year's parameters
        if params is None:
            continue
        upto = x[x.index < pd.Timestamp(y + 1, 1, 1)]
        filt = arch_model(upto, **spec).fix(params)
        in_year = upto.index.year == y
        sig = filt.conditional_volatility[in_year]
        out.loc[sig.index, "sigma"] = sig
        out.loc[sig.index, "surprise"] = (filt.resid[in_year] / sig).abs()
    return out


# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------
def stock_panel(universe: pd.DataFrame, prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Long table: one row per stock per trading day with ret, mkt_ret, beta, ar."""
    idx_ret = {t: log_returns(price_series(prices[t]))
               for t in universe.loc[universe["role"] == "index", "ticker"] if t in prices}
    rows = []
    for r in universe[universe["role"] == "member"].itertuples(index=False):
        if r.ticker not in prices or prices[r.ticker].empty:
            continue
        bench = benchmark_for(r.ticker, r.market)
        if bench not in idx_ret:
            raise KeyError(f"benchmark {bench} for {r.ticker} missing from prices")
        mm = market_model(log_returns(price_series(prices[r.ticker])), idx_ret[bench])
        mm["ticker"], mm["series"], mm["benchmark"] = r.ticker, r.series, bench
        rows.append(mm.rename_axis("date").reset_index())
    return pd.concat(rows, ignore_index=True)


def basket_panel(stocks: pd.DataFrame, min_members: int = MIN_MEMBERS) -> pd.DataFrame:
    """Equal-weighted basket returns and abnormal returns per series and day."""
    df = stocks.assign(simple=np.expm1(stocks["ret"] / 100))
    g = df.groupby(["series", "date"])
    out = g.agg(simple=("simple", "mean"), mkt_ret=("mkt_ret", "mean"),
                ar=("ar", "mean"), n_members=("ret", "count"),
                n_ar=("ar", "count")).reset_index()
    # equal-weighted portfolio rebalanced daily: average the SIMPLE returns, then
    # convert back to a log return (averaging log returns would understate growth)
    out["ret"] = 100 * np.log1p(out.pop("simple"))
    out.loc[out["n_members"] < min_members, ["ret", "mkt_ret"]] = np.nan
    out.loc[out["n_ar"] < min_members, "ar"] = np.nan
    return out.drop(columns="n_ar")


def build_daily_panel(universe: pd.DataFrame, prices: dict[str, pd.DataFrame],
                      analysis_start: str = "2016-01-04") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (panel, stocks).

    panel: one row per series x trading day from analysis_start, for the 4 indices
    and 21 baskets, with ret, ar, sigma, surprise, abs_ar, n_members.
    """
    meta = universe.drop_duplicates("series").set_index("series")[["market", "sector"]]
    stocks = stock_panel(universe, prices)
    baskets = basket_panel(stocks)

    index_rows = []
    for r in universe[universe["role"] == "index"].itertuples(index=False):
        if r.ticker not in prices or prices[r.ticker].empty:
            continue
        ret = log_returns(price_series(prices[r.ticker]))
        index_rows.append(pd.DataFrame({"series": r.series, "date": ret.index, "ret": ret.to_numpy(),
                                        "mkt_ret": ret.to_numpy(), "ar": ret.to_numpy(),
                                        "n_members": 1}))
    panel = pd.concat([baskets, *index_rows], ignore_index=True)

    first_year = pd.Timestamp(analysis_start).year
    vol = []
    for series, grp in panel.groupby("series"):
        s = grp.set_index("date")["ar"]
        g = garch_surprise(s, first_year=first_year)
        g["series"] = series
        vol.append(g.rename_axis("date").reset_index())
    panel = panel.merge(pd.concat(vol, ignore_index=True), on=["series", "date"], how="left")

    panel = panel.sort_values(["series", "date"])
    # calendar days since the series' previous trading day: returns after long
    # closures (Chinese New Year, Golden Week) contain several days of news
    panel["gap_days"] = panel.groupby("series")["date"].diff().dt.days
    panel["abs_ar"] = panel["ar"].abs()
    panel = panel.join(meta, on="series")
    panel["kind"] = np.where(panel["sector"] == "index", "index", "basket")
    panel = panel[panel["date"] >= pd.Timestamp(analysis_start)]
    cols = ["date", "series", "market", "sector", "kind", "ret", "mkt_ret", "ar",
            "sigma", "surprise", "abs_ar", "n_members", "gap_days"]
    return (panel[cols].sort_values(["series", "date"]).reset_index(drop=True),
            stocks[stocks["date"] >= pd.Timestamp(analysis_start)].reset_index(drop=True))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------
def series_summary(panel: pd.DataFrame, stocks: pd.DataFrame) -> pd.DataFrame:
    """One row per series: coverage, volatility, average beta, extreme days."""
    beta = stocks.groupby("series")["beta"].mean()
    rows = []
    for series, g in panel.groupby("series"):
        g = g.dropna(subset=["ret"])
        top = g.loc[g["surprise"].idxmax()] if g["surprise"].notna().any() else None
        rows.append({
            "series": series, "market": g["market"].iat[0], "sector": g["sector"].iat[0],
            "first_date": g["date"].min().date(), "last_date": g["date"].max().date(),
            "days": len(g),
            "ann_vol_ret_%": round(g["ret"].std() * np.sqrt(252), 1),
            "ann_vol_ar_%": round(g["ar"].std() * np.sqrt(252), 1),
            "avg_beta": round(beta.get(series, np.nan), 2),
            "days_surprise_gt_3": int((g["surprise"] > 3).sum()),
            "biggest_surprise_day": None if top is None else top["date"].date(),
            "biggest_surprise": None if top is None else round(top["surprise"], 1),
        })
    order = {"index": 0, "ai_chips": 1, "software": 2, "defence": 3, "autos_ev": 4,
             "energy": 5, "banks": 6, "staples": 7}
    out = pd.DataFrame(rows)
    out["_o"] = out["sector"].map(order).fillna(9)
    return out.sort_values(["_o", "market"]).drop(columns="_o").reset_index(drop=True)


def top_surprise_days(panel: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The n largest surprise days per series - the events the news step must explain."""
    return (panel.dropna(subset=["surprise"])
            .sort_values("surprise", ascending=False)
            .groupby("series", sort=False).head(n)
            .sort_values(["series", "surprise"], ascending=[True, False])
            [["series", "date", "ret", "ar", "sigma", "surprise"]]
            .reset_index(drop=True))
