"""Models and the walk-forward backtest.

Models compared:
  seasonal_naive  5-year average change for the same week (the bar to beat)
  ridge           linear model on degree days + seasonality + lags
  xgb             XGBoost on every feature
  xgb_on_ridge    XGBoost fit to the ridge residuals. Trees can't extrapolate,
                  so a record cold snap would cap out at the largest withdrawal
                  seen in training; the linear base carries the extremes and
                  the trees correct the nonlinear part.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from . import config, features, weights
from .features import feature_columns

RIDGE_COLS = [
    "us_hdd", "us_cdd", "us_hdd_lag1", "us_cdd_lag1", "us_hdd_anom", "us_cdd_anom",
    "chg_lag1", "chg_seasonal_norm", "storage_vs_5yr_lag1",
    "woy_sin", "woy_cos", "hol_christmas", "hol_thanksgiving",
]


def _ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-5, 3, 33)))


class Model:
    """Common fit/predict interface."""

    def __init__(self, kind: str, xgb_params: dict | None = None,
                 exclude: tuple[str, ...] | None = None):
        self.kind = kind
        self.xgb_params = xgb_params or config.XGB_PARAMS
        # Feature groups to leave out (features.FEATURE_GROUPS); None = config default.
        self.exclude = exclude

    def fit(self, df: pd.DataFrame):
        y = df["target"]
        if self.kind in ("ridge", "xgb_on_ridge"):
            self.ridge = _ridge().fit(df[RIDGE_COLS], y)
        if self.kind == "xgb":
            self.cols = feature_columns(df, self.exclude)
            self.xgb = XGBRegressor(**self.xgb_params).fit(df[self.cols], y)
        if self.kind == "xgb_on_ridge":
            self.cols = feature_columns(df, self.exclude)
            resid = y - self.ridge.predict(df[RIDGE_COLS])
            self.xgb = XGBRegressor(**self.xgb_params).fit(df[self.cols], resid)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "seasonal_naive":
            return df["chg_seasonal_norm"].to_numpy()
        if self.kind == "ridge":
            return self.ridge.predict(df[RIDGE_COLS])
        if self.kind == "xgb":
            return self.xgb.predict(df[self.cols])
        if self.kind == "xgb_on_ridge":
            return self.ridge.predict(df[RIDGE_COLS]) + self.xgb.predict(df[self.cols])
        raise ValueError(self.kind)


MODEL_KINDS = ["seasonal_naive", "ridge", "xgb", "xgb_on_ridge"]


def walk_forward(df: pd.DataFrame, kinds=MODEL_KINDS, weight_mode: str = "hand",
                 start: str = config.BACKTEST_START,
                 refit_every: int = config.REFIT_EVERY_WEEKS,
                 exclude: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Expanding-window backtest. Each block of `refit_every` weeks is predicted
    by models (and, for weight_mode='fitted', city weights) fitted only on
    weeks strictly before the block. weight_mode='none' uses df as given."""
    labelled = df[df["target"].notna()]
    test_idx = labelled.index[labelled.index >= pd.Timestamp(start)]
    prior = weights.prior_weights() if weight_mode in ("prior", "fitted") else None
    # Re-weight the full table (not just labelled rows) so lags/anomalies line
    # up exactly with the stored table, then keep the labelled rows.
    def reweight(w):
        return features.apply_weights(df, *w).loc[labelled.index]
    if weight_mode == "none":
        fixed = labelled
    elif weight_mode in ("hand", "prior"):  # fixed weights: apply once
        fixed = reweight(weights.get_weights(weight_mode, prior=prior))
    preds = {k: [] for k in kinds}
    for i in range(0, len(test_idx), refit_every):
        block = test_idx[i:i + refit_every]
        if weight_mode == "fitted":
            data = reweight(weights.fit_weights(labelled[labelled.index < block[0]], prior))
        else:
            data = fixed
        train = data[data.index < block[0]]
        for kind in kinds:
            m = Model(kind, exclude=exclude).fit(train)
            preds[kind].append(pd.Series(m.predict(data.loc[block]), index=block))
    out = pd.DataFrame(index=test_idx)
    out["actual"] = labelled.loc[test_idx, "target"]
    for kind in kinds:
        out[kind] = pd.concat(preds[kind])
    return out


def score(bt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    winter = bt.index.month.isin([11, 12, 1, 2, 3])
    for kind in [c for c in bt.columns if c != "actual"]:
        err = bt[kind] - bt["actual"]
        rows.append({
            "model": kind,
            "MAE": err.abs().mean(),
            "RMSE": np.sqrt((err ** 2).mean()),
            "MAE_winter": err[winter].abs().mean(),
            "MAE_summer": err[~winter].abs().mean(),
            "bias": err.mean(),
        })
    return pd.DataFrame(rows).set_index("model").round(2).sort_values("MAE")


def dm_test(err_a: pd.Series, err_b: pd.Series, lags: int = 4) -> dict:
    """Diebold-Mariano test on absolute errors: is model B more accurate than A?
    Newey-West standard errors allow for errors being correlated week to week.
    Returns the MAE gain (A - B, positive = B better), t-stat and two-sided p-value."""
    from scipy import stats
    d = (err_a.abs() - err_b.abs()).dropna().to_numpy()
    n = len(d)
    dc = d - d.mean()
    var = dc @ dc / n
    for k in range(1, lags + 1):
        var += 2 * (1 - k / (lags + 1)) * (dc[k:] @ dc[:-k]) / n
    t = d.mean() / np.sqrt(var / n)
    return {"mae_gain": d.mean(), "t": t, "p": 2 * stats.norm.sf(abs(t)),
            "share_better": float((d > 0).mean()), "weeks": n}
