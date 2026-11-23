"""EIA-930 Hourly Electric Grid Monitor: US power generation by fuel.

Gas-fired power generation is the single biggest use of US gas, and EIA-930
reports it hourly with about a day's delay, so the week's actual "power burn"
is known before the storage report. Also gives wind/solar/coal/nuclear output
and total electricity demand. Fuel-level detail starts July 2018.

Keyless six-month bulk CSVs (~40 MB each), cached in data/raw/grid/.
Note: EIA revises these figures; the backtest uses today's revised values,
which is slightly kinder than what was available in real time.
"""
import time
from datetime import date

import pandas as pd
import requests

from . import config

URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{y}_{h}.csv"
GRID_DIR = config.DATA_RAW / "grid"
GRID_DIR.mkdir(parents=True, exist_ok=True)
FIRST = (2018, "Jul_Dec")
GROUPS = {  # output name: substring identifying the generation column(s)
    "gas": "from Natural Gas",
    "coal": "from Coal",
    "nuclear": "from Nuclear",
    "wind": "from Wind",
    "solar": "from Solar",
}


def _halves():
    today = date.today()
    y, h = FIRST
    while (y, h) <= (today.year, "Jan_Jun" if today.month <= 6 else "Jul_Dec"):
        yield y, h
        y, h = (y, "Jul_Dec") if h == "Jan_Jun" else (y + 1, "Jan_Jun")


def _download(y, h, refresh: bool):
    path = GRID_DIR / f"EIA930_BALANCE_{y}_{h}.csv"
    today = date.today()
    current = (y, h) == (today.year, "Jan_Jun" if today.month <= 6 else "Jul_Dec")
    stale = current and (time.time() - path.stat().st_mtime > 12 * 3600) if path.exists() else True
    if path.exists() and not stale and not refresh:
        return path
    print(f"  grid {y} {h}")
    for attempt in range(4):
        try:
            r = requests.get(URL.format(y=y, h=h), timeout=300,
                             headers={"User-Agent": "Mozilla/5.0 (research script)"})
            r.raise_for_status()
            path.write_bytes(r.content)
            return path
        except requests.RequestException as e:
            print(f"    retry ({type(e).__name__})")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Could not download grid file {y} {h}")


def _daily(path) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    def pick(substr):  # prefer EIA's cleaned "(Adjusted)" columns, else raw
        gen = [c for c in header if c.startswith("Net Generation (MW)") and substr in c]
        adj = [c for c in gen if c.endswith("(Adjusted)")]
        raw = [c for c in gen if "(Imputed)" not in c and "(Adjusted)" not in c]
        return adj or raw
    cols = {k: pick(v) for k, v in GROUPS.items()}
    load = "Demand (MW) (Adjusted)" if "Demand (MW) (Adjusted)" in header else "Demand (MW)"
    use = ["Data Date", load, *[c for cs in cols.values() for c in cs]]
    d = pd.read_csv(path, usecols=use, thousands=",", low_memory=False)
    d["date"] = pd.to_datetime(d["Data Date"], format="%m/%d/%Y")
    out = pd.DataFrame({"load": d[load]})
    for k, cs in cols.items():
        out[k] = d[cs].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    out["date"] = d["date"]
    daily = out.groupby("date").sum(min_count=1) / 1000  # MW-hours -> GWh
    daily["n_ba_hours"] = d.groupby("date").size()
    return daily


def load_weekly(refresh: bool = False) -> pd.DataFrame:
    print("Grid (EIA-930):")
    daily = pd.concat([_daily(_download(y, h, refresh)) for y, h in _halves()]).sort_index()
    daily = daily[~daily.index.duplicated(keep="last")]
    # Drop trailing days that are still filling in (far fewer reports than usual).
    typical = daily["n_ba_hours"].rolling(28, min_periods=7).median()
    daily = daily[daily["n_ba_hours"] >= 0.9 * typical.ffill()]
    wk = daily.drop(columns="n_ba_hours").resample("W-FRI").sum(min_count=1)
    wk["grid_days"] = daily["load"].resample("W-FRI").count()
    wk.loc[wk["grid_days"] < 7, list(GROUPS) + ["load"]] = float("nan")
    return wk.add_prefix("grid_").rename(columns={"grid_grid_days": "grid_days"})
