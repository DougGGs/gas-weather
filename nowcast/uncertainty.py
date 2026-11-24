"""A range for the production estimate (the blend), learned from its own errors.

The blend's walk-forward backtest gives an honest error for every week since
2016 (actual - blend, each week predicted without seeing it). Quantile models
learn, from the same week's features, where that error tends to land:
the 10th, 25th, 50th, 75th and 90th percentiles. Adding those offsets to the
blend gives a range for the single number we publish, which can be wider in
hard weeks (cold snaps, holidays, national and regional models disagreeing)
and narrower in quiet ones.

Methods compared walk-forward (`backtest`), each using only earlier errors:
  seasonal   past errors from within +/- 6 weeks of the same time of year
             (the method the ensemble used before; same range every year)
  linear_q   linear quantile regression on a small set of features
  xgb_q      XGBoost quantile model, heavily regularised (only ~570 errors)

These ranges cover *model* error with the week's actual weather. For weeks
still partly forecast, `ensemble` adds the weather spread on top.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import QuantileRegressor
from xgboost import XGBRegressor

from . import config

QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
QCOLS = [f"q{int(q * 100):02d}" for q in QUANTILES]
EVAL_START = pd.Timestamp("2018-01-01")   # first two backtest years only train the range models
REFIT_EVERY = 4
SEASON_WINDOW_WEEKS = 6
DEFAULT_METHOD = "xgb_q"
ERR_LAG = 2   # weeks: the error of week W-2 is published before week W ends

# Chosen up front for what could make a week hard to call, not searched over.
TABLE_FEATURES = ["us_hdd", "us_cdd", "us_hdd_anom", "us_cdd_anom", "us_hdd_chg", "us_cdd_chg",
                  "woy_sin", "woy_cos", "hol_christmas", "hol_new_year", "hol_thanksgiving",
                  "hol_july4", "chg_lag1_vs_norm", "storage_vs_5yr_lag1", "lng_capacity_chg"]

XGB_Q_PARAMS = dict(objective="reg:quantileerror", quantile_alpha=np.array(QUANTILES),
                    n_estimators=300, learning_rate=0.03, max_depth=2, min_child_weight=15,
                    subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, random_state=42)


def recent_error_features(err: pd.Series, weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """The blend's errors come in streaks (correlation 0.27 with the error two weeks
    earlier). Using only errors at least ERR_LAG weeks old, which are always published
    by nowcast time: their recent average (direction) and average size (scale)."""
    e = err.sort_index()
    out = {}
    for wk in weeks:
        past = e[e.index <= wk - pd.Timedelta(weeks=ERR_LAG)]
        out[wk] = {"err_recent_mean": past.iloc[-4:].mean() if len(past) else np.nan,
                   "err_recent_abs": past.iloc[-8:].abs().mean() if len(past) else np.nan}
    return pd.DataFrame.from_dict(out, orient="index")


def design(wtable: pd.DataFrame, preds: pd.DataFrame, err_hist: pd.Series | None = None) -> pd.DataFrame:
    """Features for the range models. `wtable` = weighted feature table, `preds` =
    blend output with national, regions_sum, combined (same index), `err_hist` =
    known past blend errors (actual - blend)."""
    X = wtable.loc[preds.index, TABLE_FEATURES].copy()
    X["blend"] = preds["combined"]
    X["nat_minus_reg"] = preds["national"] - preds["regions_sum"]
    if err_hist is not None:
        X = X.join(recent_error_features(err_hist, preds.index))
    return X


def _linear_x(X: pd.DataFrame) -> pd.DataFrame:
    """Absolute values let a linear model widen the range on both sides."""
    Z = X.copy()
    for c in ["err_recent_mean", "us_hdd_anom", "us_cdd_anom", "us_hdd_chg", "us_cdd_chg", "nat_minus_reg",
              "chg_lag1_vs_norm", "lng_capacity_chg"]:
        Z["abs_" + c] = Z[c].abs()
    return Z


class RangeModel:
    """Quantiles of (actual - blend) given the week's features."""

    def __init__(self, method: str = DEFAULT_METHOD):
        self.method = method

    def fit(self, X: pd.DataFrame, err: pd.Series, woy: pd.Series | None = None):
        if self.method == "seasonal":
            self.err, self.woy = err.to_numpy(), woy.to_numpy()
        elif self.method == "xgb_q":
            self.m = XGBRegressor(**XGB_Q_PARAMS).fit(X, err)
        elif self.method == "linear_q":
            Z = _linear_x(X)
            self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
            Zs = ((Z - self.mu) / self.sd).fillna(0)
            self.m = [QuantileRegressor(quantile=q, alpha=0.02, solver="highs").fit(Zs, err)
                      for q in QUANTILES]
        else:
            raise ValueError(self.method)
        return self

    def predict(self, X: pd.DataFrame, woy: pd.Series | None = None) -> pd.DataFrame:
        if self.method == "seasonal":
            rows = []
            for w in woy.to_numpy():
                d = np.abs(self.woy - w)
                e = self.err[np.minimum(d, 52 - d) <= SEASON_WINDOW_WEEKS]
                rows.append(np.quantile(e, QUANTILES))
            q = np.array(rows)
        elif self.method == "xgb_q":
            q = self.m.predict(X)
        else:
            Zs = ((_linear_x(X) - self.mu) / self.sd).fillna(0)
            q = np.column_stack([m.predict(Zs) for m in self.m])
        return pd.DataFrame(np.sort(q, axis=1), index=X.index, columns=QCOLS)  # no crossing


def _woy(idx: pd.DatetimeIndex) -> pd.Series:
    return pd.Series(idx.isocalendar().week.astype(int).to_numpy(), index=idx)


def backtest(bt: pd.DataFrame, wtable: pd.DataFrame,
             methods=("seasonal", "linear_q", "xgb_q"), recent_errors: bool = True) -> pd.DataFrame:
    """Walk-forward: every REFIT_EVERY weeks from EVAL_START, fit each method on the
    errors of earlier weeks only and predict the next block. Returns one row per
    week: actual error plus each method's quantile offsets."""
    bt = bt.dropna(subset=["actual", "combined"])
    err = (bt["actual"] - bt["combined"]).rename("error")
    X = design(wtable, bt, err if recent_errors else None)
    woy = _woy(bt.index)
    test = bt.index[bt.index >= EVAL_START]
    out = {m: [] for m in methods}
    for i in range(0, len(test), REFIT_EVERY):
        block = test[i: i + REFIT_EVERY]
        train = bt.index[bt.index < block[0]]
        for m in methods:
            rm = RangeModel(m).fit(X.loc[train], err.loc[train], woy.loc[train])
            out[m].append(rm.predict(X.loc[block], woy.loc[block]).add_prefix(m + "_"))
    res = pd.concat([err.loc[test], bt.loc[test, "combined"].rename("blend")]
                    + [pd.concat(v) for v in out.values()], axis=1)
    return res


CAL_WINDOW = 104   # weeks of past out-of-sample results used to calibrate the width
CAL_MIN = 52
PAIRS = (("q10", "q90", 0.80), ("q25", "q75", 0.50))


def _cqr_adjust(err: np.ndarray, lo: np.ndarray, hi: np.ndarray, cover: float) -> float:
    """Conformal adjustment: how much to widen (or narrow, if negative) both ends of
    a band so that it would have covered `cover` of these past errors."""
    score = np.maximum(lo - err, err - hi)
    n = len(score)
    return float(np.quantile(score, min(1.0, cover * (n + 1) / n)))


def calibrate(res: pd.DataFrame, methods) -> pd.DataFrame:
    """Add '<method>_cal' columns: each week's bands widened by the conformal adjustment
    from the previous CAL_WINDOW weeks of out-of-sample results (only weeks whose actual
    is already published, i.e. at least ERR_LAG weeks old). Weeks without CAL_MIN weeks
    of history get NaN."""
    out = res.copy()
    idx = res.index
    for m in methods:
        cols = {c: res[f"{m}_{c}"] for c in QCOLS}
        cal = {c: pd.Series(np.nan, index=idx) for c in QCOLS}
        for wk in idx:
            past = res.loc[(idx <= wk - pd.Timedelta(weeks=ERR_LAG))].iloc[-CAL_WINDOW:]
            if len(past) < CAL_MIN:
                continue
            cal["q50"][wk] = cols["q50"][wk]
            for lo, hi, cover in PAIRS:
                a = _cqr_adjust(past["error"].to_numpy(), past[f"{m}_{lo}"].to_numpy(),
                                past[f"{m}_{hi}"].to_numpy(), cover)
                cal[lo][wk], cal[hi][wk] = cols[lo][wk] - a, cols[hi][wk] + a
        q = np.sort(pd.DataFrame(cal).to_numpy(), axis=1)
        for j, c in enumerate(QCOLS):
            out[f"{m}_cal_{c}"] = q[:, j]
    return out


def adjustments(res: pd.DataFrame, method: str) -> dict:
    """Live conformal adjustments from the latest CAL_WINDOW weeks of the range backtest."""
    past = res.dropna(subset=[f"{method}_q10"]).iloc[-CAL_WINDOW:]
    return {(lo, hi): _cqr_adjust(past["error"].to_numpy(), past[f"{method}_{lo}"].to_numpy(),
                                  past[f"{method}_{hi}"].to_numpy(), cover)
            for lo, hi, cover in PAIRS}


def pinball(err: pd.Series, q: pd.DataFrame) -> pd.Series:
    """Mean pinball (quantile) loss per week across the five quantiles. Lower is better;
    it rewards ranges that are both honest and narrow."""
    loss = 0.0
    for tau, c in zip(QUANTILES, QCOLS):
        u = err - q[c]
        loss = loss + np.maximum(tau * u, (tau - 1) * u)
    return loss / len(QUANTILES)


def score(res: pd.DataFrame, methods) -> pd.DataFrame:
    from .models import dm_test
    e = res["error"]
    winter = res.index.month.isin([11, 12, 1, 2, 3])

    def quantiles(m):
        return res[[f"{m}_{c}" for c in QCOLS]].set_axis(QCOLS, axis=1)

    rows = []
    for m in methods:
        q = quantiles(m)
        # Compare like with like: calibrated methods against calibrated seasonal.
        b = "seasonal_cal" if m.endswith("_cal") else "seasonal"
        base = pinball(e, quantiles(b)) if b in methods else None
        pb = pinball(e, q)
        in80 = (e >= q["q10"]) & (e <= q["q90"])
        in50 = (e >= q["q25"]) & (e <= q["q75"])
        w80 = q["q90"] - q["q10"]
        r = {"method": m, "pinball": pb.mean(), "cover80": in80.mean(), "cover50": in50.mean(),
             "width80": w80.mean(), "width50": (q["q75"] - q["q25"]).mean(),
             "width80_winter": w80[winter].mean(), "width80_summer": w80[~winter].mean(),
             "cover80_winter": in80[winter].mean(), "cover80_summer": in80[~winter].mean(),
             "below_q10": (e < q["q10"]).mean(), "above_q90": (e > q["q90"]).mean(),
             # Does the width move with how hard the week actually was?
             "corr_width_abs_err": np.corrcoef(w80, (e - q["q50"]).abs())[0, 1]}
        if base is not None and m != b:
            t = dm_test(base, pb)  # positive gain = lower loss than seasonal
            r["pinball_gain_vs_seasonal"], r["p"] = t["mae_gain"], t["p"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("method")


# ---------- live ----------

def nogrid_scale() -> float:
    """Weeks without full grid data use no-grid models, which miss by more. Scale the
    range by the ratio of no-grid to full-grid national backtest errors (same weeks)."""
    a = pd.read_csv(config.OUTPUTS / "backtest_predictions.csv", index_col=0, parse_dates=True)
    b = pd.read_csv(config.OUTPUTS / "backtest_predictions_nogrid.csv", index_col=0, parse_dates=True)
    idx = a.index.intersection(b.index)
    full = (a.loc[idx, "actual"] - a.loc[idx, "xgb_on_ridge"]).abs().mean()
    nogrid = (b.loc[idx, "actual"] - b.loc[idx, "xgb_on_ridge"]).abs().mean()
    return float(max(1.0, nogrid / full))


RANGE_BT = config.OUTPUTS / "range_backtest.csv"


def known_errors(bt: pd.DataFrame, actual: pd.Series, log_path=None) -> pd.Series:
    """Every blend error published so far: the backtest, then (for later weeks) the
    last live nowcast logged before EIA's release (Thursday after the week ends)."""
    err = (bt["actual"] - bt["combined"]).dropna()
    if log_path is not None and log_path.exists():
        log = pd.read_csv(log_path, parse_dates=["week_ending"])
        if "combined" in log:
            log["run"] = pd.to_datetime(log["run_time"].str.replace(" UTC", ""))
            log = log[log["run"] < log["week_ending"] + pd.Timedelta(days=6)].dropna(subset=["combined"])
            live = log.sort_values("run").groupby("week_ending")["combined"].last()
            live = live[live.index > err.index.max()]
            live_err = (actual.reindex(live.index) - live).dropna()
            err = pd.concat([err, live_err])
    return err.sort_index()


class LiveRange:
    """Range model fitted on every backtest week, with the latest conformal widening
    (from range_backtest.csv, written by `run.py range`)."""

    def __init__(self, bt: pd.DataFrame, wtable: pd.DataFrame, log_path=None,
                 method: str = DEFAULT_METHOD):
        bt = bt.dropna(subset=["actual", "combined"])
        self.err = known_errors(bt, wtable["target"], log_path)
        self.rm = RangeModel(method).fit(design(wtable, bt, self.err), bt["actual"] - bt["combined"],
                                         _woy(bt.index))
        if RANGE_BT.exists():
            self.adj = adjustments(pd.read_csv(RANGE_BT, index_col=0, parse_dates=True), method)
        else:
            print("  (no range_backtest.csv yet: run `python run.py range`; ranges are uncalibrated)")
            self.adj = {(lo, hi): 0.0 for lo, hi, _ in PAIRS}
        self.nogrid = nogrid_scale()

    def offsets(self, wtable: pd.DataFrame, preds: pd.DataFrame, grid_full: pd.Series) -> pd.DataFrame:
        """Error quantiles (actual - blend) for unreported weeks: calibrated, and widened
        for weeks predicted with the no-grid models."""
        q = self.rm.predict(design(wtable, preds, self.err), _woy(preds.index))
        for (lo, hi), a in self.adj.items():
            q[lo], q[hi] = q[lo] - a, q[hi] + a
        q = pd.DataFrame(np.sort(q.to_numpy(), axis=1), index=q.index, columns=QCOLS)
        scale = np.where(grid_full.reindex(q.index).fillna(False).to_numpy(bool), 1.0, self.nogrid)
        mid = q["q50"]
        return q.sub(mid, axis=0).mul(scale, axis=0).add(mid, axis=0)


def sample(q: pd.Series, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draws from the error distribution implied by one week's quantiles:
    straight lines between the five quantiles, normal-shaped tails beyond 10/90."""
    u = rng.uniform(size=n)
    qs = q[QCOLS].to_numpy()
    x = np.interp(u, QUANTILES, qs)
    z10 = norm.ppf(0.10)
    lo, hi = u < QUANTILES[0], u > QUANTILES[-1]
    x[lo] = qs[2] + (qs[0] - qs[2]) * norm.ppf(u[lo]) / z10
    x[hi] = qs[2] + (qs[4] - qs[2]) * norm.ppf(u[hi]) / -z10
    return x
