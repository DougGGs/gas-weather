"""Regional storage models, and the production blend with the national model.

EIA splits the weekly number into East, Midwest, South Central, Mountain and
Pacific. Each regional model predicts its own region's change using:
  * degree days weighted to that region's cities (EIA-based prior weights),
  * the region's own lagged storage figures (national ones kept as nat_*),
  * everything else the national model sees (all cities, grid, rigs, ...).

Production estimate = average of
  * the national model (xgb_on_ridge, fitted city weights), and
  * the sum of the five regional models.
A plain 50/50 average: fitting the blend weight on the backtest would flatter it.
"""
import pandas as pd

from . import features, live, models, weights
from . import config
from .features import _prior_years_mean

STORAGE_COLS = ["chg_lag1", "chg_lag2", "chg_seasonal_norm", "chg_lag1_vs_norm",
                "storage_lag1", "storage_vs_5yr_lag1"]
KINDS = ["seasonal_naive", "ridge", "xgb_on_ridge"]
NATIONAL_SHARE = 0.5


def regional_table(df: pd.DataFrame, reg_storage: pd.Series, region: str,
                   prior: tuple[pd.Series, pd.Series]) -> pd.DataFrame:
    r = df.copy()
    for c in STORAGE_COLS:
        r["nat_" + c] = df[c]
    st = reg_storage.reindex(df.index)
    chg = st.diff()
    r["target"] = chg.where(df["target"].notna())
    r["chg_lag1"] = chg.shift(1)
    r["chg_lag2"] = chg.shift(2)
    r["chg_seasonal_norm"] = _prior_years_mean(chg)
    r["chg_lag1_vs_norm"] = r["chg_lag1"] - _prior_years_mean(chg).shift(1)
    r["storage_lag1"] = st.shift(1)
    r["storage_vs_5yr_lag1"] = (st - _prior_years_mean(st)).shift(1)
    # Degree days weighted to this region's cities only (so us_hdd = regional HDD).
    members = [n for n in config.CITIES if config.CITIES[n][2] == region]
    mask = pd.Series({n: float(n in members) for n in config.CITIES})
    wh, wc = prior[0] * mask, prior[1] * mask
    return features.apply_weights(r, wh / wh.sum(), wc / wc.sum())


# --- Backtest -------------------------------------------------------------------

def backtest(df: pd.DataFrame, reg_storage: pd.DataFrame, national_bt: pd.DataFrame):
    """Walk-forward per region; compare the sum and the blend with the production
    national model (`national_bt` = backtest_predictions.csv)."""
    prior = weights.prior_weights()
    preds = {}
    for region in reg_storage.columns:
        print(f"  {region} ...")
        rt = regional_table(df, reg_storage[region], region, prior)
        preds[region] = models.walk_forward(rt, kinds=KINDS, weight_mode="none")

    rows = []
    for region, bt in preds.items():
        s = models.score(bt)
        rows.append({"region": region, "MAE_model": s.loc["xgb_on_ridge", "MAE"],
                     "MAE_naive": s.loc["seasonal_naive", "MAE"],
                     "avg_abs_change": round(bt["actual"].abs().mean(), 1)})
    weekly = pd.DataFrame({
        "actual": national_bt["actual"],
        "national": national_bt["xgb_on_ridge"],
        "regions_sum": sum(bt["xgb_on_ridge"] for bt in preds.values()),
        **{f"region_{r}": bt["xgb_on_ridge"] for r, bt in preds.items()},
        **{f"actual_{r}": bt["actual"] for r, bt in preds.items()},
    }).dropna()
    weekly["combined"] = NATIONAL_SHARE * weekly["national"] + (1 - NATIONAL_SHARE) * weekly["regions_sum"]
    for name in ("national", "regions_sum", "combined"):
        err = weekly[name] - weekly["actual"]
        winter = weekly.index.month.isin([11, 12, 1, 2, 3])
        rows.append({"region": f"TOTAL: {name}", "MAE_model": round(err.abs().mean(), 2),
                     "MAE_winter": round(err[winter].abs().mean(), 2),
                     "MAE_summer": round(err[~winter].abs().mean(), 2),
                     "avg_abs_change": round(weekly["actual"].abs().mean(), 1)})
    table = pd.DataFrame(rows).set_index("region")
    nat_err = weekly["national"] - weekly["actual"]
    tests = pd.DataFrame({
        name: models.dm_test(nat_err, weekly[name] - weekly["actual"])
        for name in ("regions_sum", "combined")
    }).T.round(3)
    return table, tests, weekly


# --- Live -----------------------------------------------------------------------

class Blend:
    """National + regional models fitted on every reported week, for live use."""

    def __init__(self, base_table: pd.DataFrame, w_hdd: pd.Series, w_cdd: pd.Series,
                 reg_storage: pd.DataFrame, kinds=("xgb_on_ridge",)):
        self.w = (w_hdd, w_cdd)
        self.reg_storage = reg_storage
        self.prior = weights.prior_weights()
        nat = features.apply_weights(base_table, *self.w)
        self.national = live.fit_live_models(nat[nat["target"].notna()], kinds=list(kinds))
        self.regional = {}
        for region in reg_storage.columns:
            rt = regional_table(base_table, reg_storage[region], region, self.prior)
            self.regional[region] = live.fit_live_models(rt[rt["target"].notna()],
                                                         kinds=["xgb_on_ridge"])

    def predict(self, table: pd.DataFrame, weeks: pd.DatetimeIndex) -> pd.DataFrame:
        """Predict consecutive unreported `weeks` (table = hand-weighted base layout)."""
        nat_rows = features.apply_weights(table, *self.w).loc[weeks]
        nat, nat_x = live.predict_weeks(nat_rows, self.national, return_rows=True)
        out = nat.rename(columns={"xgb_on_ridge": "national"})
        reg_total = 0.0
        for region, fitted in self.regional.items():
            rows = regional_table(table, self.reg_storage[region], region, self.prior).loc[weeks].copy()
            # Chained weeks: national storage figures come from the national chain.
            for wk, x in zip(weeks, nat_x):
                for c in STORAGE_COLS:
                    if pd.isna(rows.at[wk, "nat_" + c]):
                        rows.at[wk, "nat_" + c] = x[c].iloc[0]
            p = live.predict_weeks(rows, fitted)["xgb_on_ridge"]
            out[f"region_{region}"] = p
            reg_total = reg_total + p
        out["regions_sum"] = reg_total
        out["combined"] = NATIONAL_SHARE * out["national"] + (1 - NATIONAL_SHARE) * out["regions_sum"]
        return out
