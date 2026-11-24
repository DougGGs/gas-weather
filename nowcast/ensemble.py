"""Ensemble weather -> a range for each upcoming storage week.

Weather centres run their forecast many times with slightly nudged starting
conditions ("members"). Open-Meteo serves them free:
  gfs    US GFS ensemble,        31 members, 16 days ahead
  ecmwf  European IFS ensemble,  51 members, ~15 days ahead
For each member we rebuild the week's city degree days (observed days + that
member's forecast days), run the model, and get one storage prediction per
member. The spread across members is the *weather* uncertainty. Adding the
model's own errors gives the *total* uncertainty. Those come from the range
model in uncertainty.py (quantiles of the blend's error given the week's
features, calibrated), applied to each member's own prediction.

Every run is appended to outputs/ensemble_log.csv, so you can see how the
predicted storage change moves as forecasts update (the "revision"), which
is what drives gas prices and option volatility between reports.
"""
import time
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import requests

from . import config, data_weather, features

ENSEMBLE_URL = "https://ensemble-api.open-meteo.com/v1/ensemble"
# gfs_seamless = 0.25 deg for 10 days, then 0.5 deg out to 16 (gfs025 alone stops at 10).
ENSEMBLES = {"gfs": ("gfs_seamless", 16), "ecmwf": ("ecmwf_ifs025", 15)}
LOG = config.OUTPUTS / "ensemble_log.csv"
RESIDUAL_DRAWS = 200      # model-error draws per member for the total range
SEASON_WINDOW_WEEKS = 6   # use backtest errors from within +/- this many weeks of the year


def _fetch_members(lat: float, lon: float, model: str, days: int) -> pd.DataFrame:
    """Daily mean temperature (F) per member; index = local date."""
    params = dict(latitude=lat, longitude=lon, hourly="temperature_2m", models=model,
                  temperature_unit="fahrenheit", forecast_days=days, timezone="auto")
    for attempt in range(6):
        try:
            r = requests.get(ENSEMBLE_URL, params=params, timeout=120)
            if r.status_code == 429:
                time.sleep(30 * (attempt + 1))
                continue
            r.raise_for_status()
            break
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"Ensemble request kept failing ({model})")
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    h = h.set_index("time")
    day = h.index.normalize()
    counts = h.groupby(day).count().min(axis=1)
    daily = h.groupby(day).mean()[counts == 24]  # whole days only
    daily.columns = [f"m{i:02d}" for i in range(daily.shape[1])]  # m00 = control run
    return daily


def _observed_daily_temps() -> pd.DataFrame:
    """Observed daily mean temperature per city for days before today."""
    today = pd.Timestamp(date.today())
    obs = {}
    for name in config.CITIES:
        d = data_weather.city_daily(name)
        obs[name] = d.loc[d.index < today, "temperature_2m_mean"]
    return pd.DataFrame(obs)


def _member_weekly_dd(obs: pd.DataFrame, members: dict[str, pd.DataFrame], m: str,
                      weeks: pd.DatetimeIndex) -> pd.DataFrame:
    """Weekly city HDD/CDD for target weeks: observed days + member m's forecast days."""
    today = pd.Timestamp(date.today())
    out = {}
    for name in config.CITIES:
        fc = members[name][m]
        t = pd.concat([obs[name], fc[fc.index >= today]]).sort_index()
        t = t[~t.index.duplicated(keep="first")]
        hdd = (config.HDD_BASE_F - t).clip(lower=0).resample("W-FRI").sum(min_count=7)
        cdd = (t - config.HDD_BASE_F).clip(lower=0).resample("W-FRI").sum(min_count=7)
        out[f"city_{name}_hdd"] = hdd.reindex(weeks)
        out[f"city_{name}_cdd"] = cdd.reindex(weeks)
    return pd.DataFrame(out, index=weeks)


def _season_residuals(bt_path, weeks, col: str = "xgb_on_ridge") -> dict:
    """Backtest errors (actual - prediction) from the same time of year as each week."""
    bt = pd.read_csv(bt_path, index_col=0, parse_dates=True)
    err = (bt["actual"] - bt[col]).dropna()
    woy = err.index.isocalendar().week.astype(int).to_numpy()
    out = {}
    for wk in weeks:
        w = wk.isocalendar().week
        dist = np.minimum(abs(woy - w), 52 - abs(woy - w))
        out[wk] = err[dist <= SEASON_WINDOW_WEEKS].to_numpy()
    return out


def run(base_table: pd.DataFrame, blend, resid_path, resid_col: str,
        nogrid_resid_path=None, live_range=None) -> pd.DataFrame:
    """Predict every unreported week covered by the ensembles with the production
    blend (regional.Blend). `base_table` is the stored (hand-weighted) table; each
    member's city degree days are written into it and the blend re-weights them.
    Model-error draws come from `live_range` (uncertainty.LiveRange) when given;
    otherwise from backtest errors at the same time of year: `resid_path[resid_col]`
    (weeks with grid data) or the no-grid national backtest (weeks without)."""
    lab_idx = base_table.index[base_table["target"].notna()]
    unreported = base_table.index[base_table.index > lab_idx.max()]
    obs = _observed_daily_temps()

    rng = np.random.default_rng(0)
    rows, member_preds, member_offsets = [], {}, {}
    grid_full_all = (base_table["grid_days"] == 7) if "grid_days" in base_table         else pd.Series(False, index=base_table.index)
    for ens, (model, days) in ENSEMBLES.items():
        print(f"  {ens} ensemble:")
        members = {}
        for name, (lat, lon, _, _) in config.CITIES.items():
            members[name] = _fetch_members(lat, lon, model, days)
            time.sleep(0.5)
        member_names = list(next(iter(members.values())).columns)
        last_fc_day = min(m.index.max() for m in members.values())
        # Unreported weeks whose last day (Friday) the ensemble still reaches.
        all_weeks = unreported[unreported <= last_fc_day]
        table = base_table
        preds, offsets = [], {}
        for m in member_names:
            dd = _member_weekly_dd(obs, members, m, all_weeks)
            t = table.copy()
            t.loc[all_weeks, dd.columns] = dd
            t.loc[all_weeks, "wx_days"] = dd.filter(like="_hdd").notna().all(axis=1).mul(7)
            weeks = all_weeks[(t.loc[all_weeks, "wx_days"] == 7).to_numpy()]
            full = blend.predict(t, weeks)
            preds.append(full["combined"].rename(m))
            if live_range is not None:
                wt = features.apply_weights(t, *blend.w)
                offsets[m] = live_range.offsets(wt, full, grid_full_all)
        P = pd.concat(preds, axis=1)  # weeks x members
        member_preds[ens] = P
        member_offsets.update({(ens, m): o for m, o in offsets.items()})
        print(f"    {len(member_names)} members, weeks {', '.join(str(w.date()) for w in P.index)}")

    wks = pd.DatetimeIndex(sorted(set().union(*[p.index for p in member_preds.values()])))
    resid = _season_residuals(resid_path, wks, resid_col)
    nogrid_resid = _season_residuals(nogrid_resid_path, wks) if nogrid_resid_path else resid
    run_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    from .uncertainty import sample
    for ens in [*ENSEMBLES, "all"]:
        names = list(ENSEMBLES) if ens == "all" else [ens]
        for wk in wks:
            v, draws = [], []
            for e in names:
                P = member_preds[e]
                if wk not in P.index:
                    continue
                for m, val in P.loc[wk].dropna().items():
                    v.append(val)
                    if live_range is not None:
                        draws.append(val + sample(member_offsets[(e, m)].loc[wk], RESIDUAL_DRAWS, rng))
                    else:
                        r = (resid if grid_full_all.get(wk, False) else nogrid_resid)[wk]
                        draws.append(val + rng.choice(r, size=RESIDUAL_DRAWS))
            if not v:
                continue
            v, total = np.array(v), np.concatenate(draws)
            rows.append({
                "run_time": run_time, "week_ending": wk.date(), "ensemble": ens, "members": len(v),
                "mean": v.mean(), "weather_sd": v.std(ddof=1) if len(v) > 1 else 0.0,
                "weather_p10": np.percentile(v, 10), "weather_p90": np.percentile(v, 90),
                "total_p10": np.percentile(total, 10), "total_p50": np.percentile(total, 50),
                "total_p90": np.percentile(total, 90),
                "total_p25": np.percentile(total, 25), "total_p75": np.percentile(total, 75),
                "range_method": "quantile" if live_range is not None else "seasonal",
            })
    out = pd.DataFrame(rows).round(1)
    _append_log(out)
    return out


def _append_log(out: pd.DataFrame):
    if LOG.exists():
        log = pd.concat([pd.read_csv(LOG), out.astype({"week_ending": str})], ignore_index=True)
    else:
        log = out
    log.to_csv(LOG, index=False)


def revisions() -> pd.DataFrame:
    """Change in the pooled ensemble mean between the last two runs, per week."""
    if not LOG.exists():
        return pd.DataFrame()
    log = pd.read_csv(LOG)
    log = log[log["ensemble"] == "all"]
    runs = sorted(log["run_time"].unique())
    if len(runs) < 2:
        return pd.DataFrame()
    a = log[log["run_time"] == runs[-2]].set_index("week_ending")["mean"]
    b = log[log["run_time"] == runs[-1]].set_index("week_ending")["mean"]
    return pd.DataFrame({"previous_run": a, "latest_run": b, "revision": b - a}).dropna().round(1)
