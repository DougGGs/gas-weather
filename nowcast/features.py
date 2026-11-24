"""Turn daily city weather + EIA series into one weekly modelling table.

Timing (what's knowable when we nowcast week t, at the end of Friday t):
  * weather for week t (Sat..Fri): yes, observed (or forecast for future days)
  * storage change for week t-1: yes, EIA publishes it on Thursday of week t
  * storage change for week t: NO, this is the target (published Thursday t+1)
Every non-weather feature below is lagged at least one week to respect that.

Per-city weekly HDD/CDD are always stored. The national and regional
aggregates are built from them by `apply_weights`, so they can be rebuilt
with different city weights (see weights.py).
"""
import numpy as np
import pandas as pd

from . import config

YEARS_BACK = 5  # "normal" = mean of the same week over the prior 5 years
CITY_NAMES = list(config.CITIES)
REGIONS = sorted({v[2] for v in config.CITIES.values()})


def _weekly_city(df: pd.DataFrame) -> pd.DataFrame:
    t = df["temperature_2m_mean"]
    daily = pd.DataFrame({
        "hdd": (config.HDD_BASE_F - t).clip(lower=0),
        "cdd": (t - config.HDD_BASE_F).clip(lower=0),
        "wind": df["wind_speed_10m_max"],
        "solar": df["shortwave_radiation_sum"],
        "n_days": t.notna().astype(int),
        "n_fcst_days": df["is_forecast"] * t.notna(),
    })
    # W-FRI bins are (Fri, Fri] = Sat..Fri, matching EIA storage weeks.
    wk = daily.resample("W-FRI")
    return pd.concat([
        wk[["hdd", "cdd", "n_days", "n_fcst_days"]].sum(),
        wk[["wind", "solar"]].mean(),
    ], axis=1)


def weekly_weather(daily: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = {n: _weekly_city(d) for n, d in daily.items()}
    hand = np.array([config.CITIES[n][3] for n in CITY_NAMES], dtype=float)
    out = {}
    for n in CITY_NAMES:
        out[f"city_{n}_hdd"] = frames[n]["hdd"]
        out[f"city_{n}_cdd"] = frames[n]["cdd"]
    for col in ("wind", "solar"):  # these keep the hand weights
        m = pd.concat([frames[n][col] for n in CITY_NAMES], axis=1)
        out[f"us_{col}"] = (m * hand).sum(axis=1, min_count=1) / hand.sum()
    out["wx_days"] = pd.concat([frames[n]["n_days"] for n in CITY_NAMES], axis=1).min(axis=1)
    out["wx_fcst_days"] = pd.concat([frames[n]["n_fcst_days"] for n in CITY_NAMES], axis=1).max(axis=1)
    return pd.DataFrame(out)


def _prior_years_mean(s: pd.Series, years: int = YEARS_BACK) -> pd.Series:
    """Mean of the same week in each of the previous `years` years (52-week shifts)."""
    return pd.concat([s.shift(52 * k) for k in range(1, years + 1)], axis=1).mean(axis=1)


def _weighted(df: pd.DataFrame, kind: str, w: pd.Series, cities) -> pd.Series:
    cols = [f"city_{n}_{kind}" for n in cities]
    ww = w[list(cities)].to_numpy(dtype=float)
    if ww.sum() <= 0:  # e.g. a region whose cities all got zero weight
        ww = np.ones(len(cols))
    return (df[cols] * ww).sum(axis=1, min_count=1) / ww.sum()


def apply_weights(df: pd.DataFrame, w_hdd: pd.Series, w_cdd: pd.Series) -> pd.DataFrame:
    """(Re)build national and regional degree days, and everything derived from them."""
    df = df.copy()
    for kind, w in (("hdd", w_hdd), ("cdd", w_cdd)):
        df[f"us_{kind}"] = _weighted(df, kind, w, CITY_NAMES)
        for reg in REGIONS:
            members = [n for n in CITY_NAMES if config.CITIES[n][2] == reg]
            df[f"{reg.lower().replace(' ', '_')}_{kind}"] = _weighted(df, kind, w, members)
        col = f"us_{kind}"
        df[f"{col}_lag1"] = df[col].shift(1)
        df[f"{col}_chg"] = df[col] - df[col].shift(1)
        df[f"{col}_anom"] = df[col] - _prior_years_mean(df[col])
    return df


def _holiday_flags(idx: pd.DatetimeIndex) -> pd.DataFrame:
    start = idx - pd.Timedelta(days=6)  # Saturday that opens the week
    def contains(month, day):
        return np.array([
            any((d.month, d.day) == (month, day) for d in pd.date_range(s, e))
            for s, e in zip(start, idx)
        ], dtype=int)
    thanksgiving = np.array([
        any(d.month == 11 and d.weekday() == 3 and 22 <= d.day <= 28 for d in pd.date_range(s, e))
        for s, e in zip(start, idx)
    ], dtype=int)
    return pd.DataFrame({
        "hol_christmas": contains(12, 25),
        "hol_new_year": contains(1, 1),
        "hol_thanksgiving": thanksgiving,
        "hol_july4": contains(7, 4),
    }, index=idx)


HEAT_RATE_MMBTU_PER_MWH = 7.4   # typical US gas fleet efficiency
MMBTU_PER_BCF = 1.037e6


def _grid_features(grid: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Power-sector features for week t (observed during the week, so no lag needed)."""
    g = grid.reindex(idx)
    out = pd.DataFrame(index=idx)
    for col in ("grid_gas", "grid_coal", "grid_nuclear", "grid_wind", "grid_solar", "grid_load"):
        out[col] = g[col]
    # Gas burned by power plants, in the same units as the target.
    out["grid_power_burn_bcf"] = g["grid_gas"] * 1000 * HEAT_RATE_MMBTU_PER_MWH / MMBTU_PER_BCF
    out["grid_gas_share"] = g["grid_gas"] / g["grid_load"]
    out["grid_renew_share"] = (g["grid_wind"] + g["grid_solar"]) / g["grid_load"]
    out["grid_gas_chg"] = g["grid_gas"] - g["grid_gas"].shift(1)
    out["grid_gas_yoy"] = g["grid_gas"] - g["grid_gas"].shift(52)
    # Gas burn by grid region (Texas, PJM, MISO, ...): named gridreg_* so the
    # group can be switched on/off on its own.
    for col in [c for c in g.columns if c.startswith("grid_gas_")]:
        out["gridreg_" + col.removeprefix("grid_gas_")] = g[col]
    out["grid_days"] = g["grid_days"]
    return out


def _supply_features(nuclear: pd.DataFrame | None, rigs: pd.Series | None,
                     idx: pd.DatetimeIndex) -> pd.DataFrame:
    """Nuclear outages (observed during week t) and the latest published rig count."""
    out = pd.DataFrame(index=idx)
    if nuclear is not None:
        n = nuclear.reindex(idx)
        out["nuc_offline"] = n["nuc_offline"]
        out["nuc_offline_chg"] = n["nuc_offline"] - n["nuc_offline"].shift(1)
        # Refuelling outages cluster in spring/autumn: compare with a normal week.
        out["nuc_offline_anom"] = n["nuc_offline"] - _prior_years_mean(n["nuc_offline"])
        out["nuc_days"] = n["nuc_days"]
    if rigs is not None:
        r = rigs.reindex(rigs.index.union(idx)).sort_index().ffill().reindex(idx)
        out["gas_rigs"] = r
        out["gas_rigs_chg_26w"] = r - r.shift(26)
        out["gas_rigs_yoy"] = r - r.shift(52)
    return out


def _lng_features(lng: pd.DataFrame, idx: pd.DatetimeIndex) -> pd.DataFrame:
    """LNG cargo capacity leaving US ports (Bcf) in the Thu-Wed week that ends two
    days before storage week t ends (already indexed to the storage week)."""
    cap = lng["lng_capacity"].reindex(idx)
    out = pd.DataFrame(index=idx)
    out["lng_capacity"] = cap
    out["lng_capacity_chg"] = cap - cap.shift(1)
    # Outages / fog closures show up as a dip against the recent run-rate.
    out["lng_capacity_vs_4w"] = cap - cap.shift(1).rolling(4, min_periods=2).mean()
    return out


def build_table(storage: pd.Series, henry_hub: pd.Series, wx: pd.DataFrame,
                grid: pd.DataFrame | None = None, nuclear: pd.DataFrame | None = None,
                rigs: pd.Series | None = None, lng: pd.DataFrame | None = None) -> pd.DataFrame:
    """Weekly table with hand-weighted aggregates (re-weight later with apply_weights)."""
    # Weekly index: every storage week, plus any later weeks we have weather for.
    last = max(storage.index.max(), wx.index[wx["wx_days"] > 0].max())
    idx = pd.date_range(storage.index.min(), last, freq="W-FRI")
    df = wx.reindex(idx).copy()
    if grid is not None:
        df = df.join(_grid_features(grid, idx))
    if nuclear is not None or rigs is not None:
        df = df.join(_supply_features(nuclear, rigs, idx))
    if lng is not None:
        df = df.join(_lng_features(lng, idx))

    st = storage.reindex(idx)
    df["target"] = st.diff()

    # Storage-side features (lagged one week).
    chg = df["target"]
    df["chg_lag1"] = chg.shift(1)
    df["chg_lag2"] = chg.shift(2)
    df["chg_seasonal_norm"] = _prior_years_mean(chg)          # 5-yr avg change, same week
    df["chg_lag1_vs_norm"] = df["chg_lag1"] - _prior_years_mean(chg).shift(1)
    df["storage_lag1"] = st.shift(1)
    df["storage_vs_5yr_lag1"] = (st - _prior_years_mean(st)).shift(1)

    # Price (last full week, known before the nowcast).
    hh = henry_hub.reindex(idx)
    df["hh_lag1"] = hh.shift(1)
    df["hh_chg_4w"] = hh.shift(1) - hh.shift(5)

    # Calendar.
    woy = idx.isocalendar().week.astype(float).to_numpy()
    df["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    df["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)
    df = df.join(_holiday_flags(idx))

    from .weights import hand_weights
    df = apply_weights(df, *hand_weights())

    # Weeks with no target yet are kept: they're what we nowcast/forecast.
    return df.iloc[1:]


INFO_COLS = ["target", "wx_days", "wx_fcst_days", "grid_days", "nuc_days"]

# Feature groups that can be switched off (by column-name prefix), for
# with/without comparisons and for weeks where a group isn't available yet.
FEATURE_GROUPS = {
    "grid": ("grid_", "gridreg_"),
    "gridreg": ("gridreg_",),
    "nuclear": ("nuc_",),
    "rigs": ("gas_rigs",),
    "lng": ("lng_",),
}


def feature_columns(df: pd.DataFrame, exclude: tuple[str, ...] | None = None) -> list[str]:
    """Model inputs. `exclude` names FEATURE_GROUPS to leave out; None means the
    default set in config.EXCLUDED_FEATURE_GROUPS."""
    if exclude is None:
        exclude = config.EXCLUDED_FEATURE_GROUPS
    cols = [c for c in df.columns if c not in INFO_COLS]
    for group in exclude:
        cols = [c for c in cols if not c.startswith(FEATURE_GROUPS[group])]
    if not config.CITY_LEVEL_FEATURES:
        cols = [c for c in cols if not c.startswith("city_")]
    if not config.USE_GRID_FEATURES:
        cols = [c for c in cols if not c.startswith(FEATURE_GROUPS["grid"])]
    return cols
