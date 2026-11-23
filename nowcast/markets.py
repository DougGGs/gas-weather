"""Link the storage nowcast to markets beyond the gas price itself.

Idea: the market moves on the *surprise* in the EIA report, i.e. actual minus
what traders expected. We don't have the analyst consensus, but if our
nowcast is close to it, then (actual - our nowcast) should explain how
gas-linked stocks move on report day.

For each ticker we regress its market-adjusted report-day return (ticker
minus SPY) on the surprise, and run two checks:
  * placebo: the same surprise against the previous day's return (before the
    report was out). This should show nothing; if it does, the result is spurious.
  * naive surprise: actual minus the 5-year average for that week. If our
    surprise explains more, our nowcast is closer to market expectations.

Positive surprise = more gas injected (or less withdrawn) than expected,
which is bearish for gas.
"""
import numpy as np
import pandas as pd

from . import config

TICKERS = {
    "UNG": "US natural gas futures ETF",
    "EQT": "Gas producer (Appalachia)",
    "RRC": "Gas producer (Appalachia)",
    "AR":  "Gas producer (Appalachia)",
    "LNG": "LNG exporter (Cheniere)",
    "KMI": "Gas pipelines",
    "XLU": "Utilities sector ETF",
    "CF":  "Fertiliser maker (gas is its main cost)",
    "LYB": "Chemicals (gas-based feedstock)",
}
MARKET = "SPY"
RELEASE_LAG_DAYS = 6  # week ends Friday, EIA releases the following Thursday


def load_prices(start: str = "2015-06-01") -> pd.DataFrame:
    import yfinance as yf
    tickers = list(TICKERS) + [MARKET]
    px = yf.download(tickers, start=start, auto_adjust=True, progress=False)["Close"]
    return px.dropna(how="all")


def _release_days(week_ends: pd.DatetimeIndex, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Map each storage week to the trading day its report came out. Holiday weeks
    (e.g. Thanksgiving) move the release earlier, so take the last trading day on
    or before the usual Thursday."""
    target = week_ends + pd.Timedelta(days=RELEASE_LAG_DAYS)
    pos = trading_days.searchsorted(target, side="right") - 1
    ok = pos >= 0
    return pd.Series(trading_days[pos[ok]], index=week_ends[ok])


def _ols(x: np.ndarray, y: np.ndarray):
    """Slope, robust (HC1) t-stat and R^2 of y on x with intercept."""
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    cov = XtX_inv @ (X.T * e**2) @ X @ XtX_inv * n / (n - k)
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return beta[1], beta[1] / np.sqrt(cov[1, 1]), r2, n


def event_study(bt: pd.DataFrame, table: pd.DataFrame, px: pd.DataFrame,
                model: str = "xgb_on_ridge") -> tuple[pd.DataFrame, pd.DataFrame]:
    rets = px.pct_change() * 100
    adj = rets.sub(rets[MARKET], axis=0).drop(columns=MARKET)
    adj["UNG"] = rets["UNG"]  # gas futures aren't equities: don't market-adjust

    rel = _release_days(bt.index, px.index)
    ev = pd.DataFrame(index=rel.index)
    ev["release_day"] = rel
    ev["surprise_model"] = (bt["actual"] - bt[model]).reindex(rel.index)
    ev["surprise_naive"] = (bt["actual"] - table["chg_seasonal_norm"]).reindex(rel.index)
    day_pos = px.index.get_indexer(rel)
    prev_day = px.index[np.maximum(day_pos - 1, 0)]

    rows = []
    for t in TICKERS:
        if t not in adj or adj[t].notna().sum() < 100:
            print(f"  skipping {t}: no price data")
            continue
        r_rel = adj[t].reindex(rel).to_numpy()
        r_prev = adj[t].reindex(prev_day).to_numpy()
        b, tt, r2, n = _ols(ev["surprise_model"].to_numpy(), r_rel)
        bn, tn, r2n, _ = _ols(ev["surprise_naive"].to_numpy(), r_rel)
        bp, tp, _, _ = _ols(ev["surprise_model"].to_numpy(), r_prev)
        rows.append({
            "ticker": t, "what": TICKERS[t], "n": n,
            "pct_per_10bcf": 10 * b, "t": tt, "R2_%": 100 * r2,
            "naive_t": tn, "naive_R2_%": 100 * r2n,
            "placebo_t": tp,
        })
        ev[f"ret_{t}"] = r_rel
    res = pd.DataFrame(rows).set_index("ticker").round(2)
    return res, ev
