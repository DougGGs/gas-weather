"""Predicting weeks EIA hasn't reported yet (used by `nowcast` and `ensemble`).

Two wrinkles compared with the backtest:
  * Grid data (EIA-930) only exists for days that have happened. A week that
    isn't over has no complete grid data, so it's predicted by a model trained
    *without* grid features rather than by the full model fed blanks.
  * A week two steps ahead needs last week's storage change, which isn't
    published yet: it's filled in with our own prediction for that week.
"""
import pandas as pd

from . import config, models

ROLL_COLS = ["chg_lag2", "chg_lag1", "chg_lag1_vs_norm", "storage_lag1", "storage_vs_5yr_lag1"]
# Slow-moving inputs that don't exist yet for future days: carry the last
# known value forward (persistence) rather than handing the model a blank.
PERSIST_COLS = ["nuc_offline", "nuc_offline_anom", "hh_lag1", "hh_chg_4w",
                "gas_rigs", "gas_rigs_chg_26w", "gas_rigs_yoy", "lng_capacity"]


def fit_live_models(labelled: pd.DataFrame, kinds=models.MODEL_KINDS) -> dict:
    return {
        "grid": {k: models.Model(k).fit(labelled) for k in kinds},
        "nogrid": {k: models.Model(k, exclude=("grid", *config.EXCLUDED_FEATURE_GROUPS)).fit(labelled)
                   for k in kinds},
    }


def _roll_forward(x: pd.DataFrame, prev_x: pd.DataFrame, prev_chg: float) -> pd.DataFrame:
    x = x.copy()
    x["chg_lag2"] = prev_x["chg_lag1"].iloc[0]
    x["chg_lag1"] = prev_chg
    x["chg_lag1_vs_norm"] = prev_chg - prev_x["chg_seasonal_norm"].iloc[0]
    x["storage_lag1"] = prev_x["storage_lag1"].iloc[0] + prev_chg
    x["storage_vs_5yr_lag1"] = (prev_x["storage_vs_5yr_lag1"].iloc[0]
                                + prev_chg - prev_x["chg_seasonal_norm"].iloc[0])
    return x


def predict_weeks(rows: pd.DataFrame, fitted: dict, chain_on: str = "xgb_on_ridge",
                  return_rows: bool = False):
    """Predict consecutive unreported weeks in order, chaining storage lags.
    With return_rows, also return the (filled-in) feature row used for each week."""
    out, prev, used = [], None, []
    for wk in rows.index:
        x = rows.loc[[wk]]
        if prev is not None and pd.isna(x["chg_lag1"].iloc[0]):
            x = _roll_forward(x, *prev)
        if prev is not None:
            x = x.copy()
            for c in PERSIST_COLS:
                if c in x and pd.isna(x[c].iloc[0]):
                    x[c] = prev[0][c].iloc[0]
            if "nuc_offline_chg" in x and pd.isna(x["nuc_offline_chg"].iloc[0]):
                x["nuc_offline_chg"] = 0.0
        full_grid = "grid_days" in x and x["grid_days"].iloc[0] == 7
        ms = fitted["grid" if full_grid else "nogrid"]
        preds = {k: float(m.predict(x)[0]) for k, m in ms.items()}
        prev = (x, preds[chain_on])
        used.append(x)
        out.append({"week_ending": wk, "grid_model": full_grid, **preds})
    res = pd.DataFrame(out).set_index("week_ending")
    return (res, used) if return_rows else res
