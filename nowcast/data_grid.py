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
from datetime import date, datetime, timedelta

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

# Gas-fired generation by grid region (balancing-authority codes). These
# regions behave differently: Texas is air-conditioning + wind heavy, PJM has
# more coal/nuclear to switch against, California burns gas mostly at dusk.
# Anything not listed lands in "other" (mostly the Mountain West / Northwest).
GAS_REGIONS = {
    "pjm": ["PJM"],
    "miso": ["MISO"],
    "ercot": ["ERCO"],
    "spp": ["SWPP"],
    "southeast": ["SOCO", "TVA", "DUK", "CPLE", "CPLW", "SCEG", "SC", "LGEE", "AECI", "SEPA", "YAD"],
    "florida": ["FPL", "FPC", "TEC", "FMPP", "JEA", "SEC", "TAL", "GVL", "HST", "NSB"],
    "northeast": ["NYIS", "ISNE"],
    "california": ["CISO", "LDWP", "BANC", "IID", "TIDC"],
}
BA_TO_REGION = {ba: reg for reg, bas in GAS_REGIONS.items() for ba in bas}


def _halves():
    today = date.today()
    y, h = FIRST
    while (y, h) <= (today.year, "Jan_Jun" if today.month <= 6 else "Jul_Dec"):
        yield y, h
        y, h = (y, "Jul_Dec") if h == "Jan_Jun" else (y + 1, "Jan_Jun")


def _download(y, h, refresh: bool):
    """Path to one six-month file, or None if EIA hasn't published it yet."""
    path = GRID_DIR / f"EIA930_BALANCE_{y}_{h}.csv"
    today = date.today()
    current = (y, h) == (today.year, "Jan_Jun" if today.month <= 6 else "Jul_Dec")
    if path.exists():
        saved = path.stat().st_mtime
        # A finished half keeps refreshing until two weeks after it ends: its last days arrive late.
        end = datetime(y, 6, 30) if h == "Jan_Jun" else datetime(y, 12, 31)
        settled = saved > (end + timedelta(days=14)).timestamp()
        stale = not settled and time.time() - saved > 12 * 3600
    else:
        stale = True
    if path.exists() and not stale and not refresh:
        return path
    print(f"  grid {y} {h}")
    for attempt in range(4):
        try:
            r = requests.get(URL.format(y=y, h=h), timeout=300)
            r.raise_for_status()
            # For a file that doesn't exist, EIA sends a web page with status 200.
            if b"Balancing Authority" not in r.content[:200]:
                if path.exists():
                    print("    EIA sent no data: keeping the saved copy")
                    return path
                if current:
                    print("    not published yet: skipped")
                    return None
                raise requests.RequestException("not a data file")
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
    use = ["Balancing Authority", "Data Date", load, *[c for cs in cols.values() for c in cs]]
    d = pd.read_csv(path, usecols=use, thousands=",", low_memory=False)
    d["date"] = pd.to_datetime(d["Data Date"], format="%m/%d/%Y")
    out = pd.DataFrame({"load": pd.to_numeric(d[load], errors="coerce")})
    for k, cs in cols.items():
        out[k] = d[cs].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    out["date"] = d["date"]
    daily = out.groupby("date").sum(min_count=1) / 1000  # MW-hours -> GWh
    # Gas generation by grid region.
    region = d["Balancing Authority"].map(BA_TO_REGION).fillna("other")
    by_reg = (out.assign(region=region).groupby(["date", "region"])["gas"].sum(min_count=1)
              .unstack("region") / 1000)
    for reg in [*GAS_REGIONS, "other"]:
        daily[f"gas_{reg}"] = by_reg[reg] if reg in by_reg else float("nan")
    daily["n_ba_hours"] = d.groupby("date").size()
    return daily


def load_weekly(refresh: bool = False) -> pd.DataFrame:
    print("Grid (EIA-930):")
    paths = [_download(y, h, refresh) for y, h in _halves()]
    daily = pd.concat([_daily(p) for p in paths if p is not None]).sort_index()
    daily = daily[~daily.index.duplicated(keep="last")]
    # Drop trailing days that are still filling in (far fewer reports than usual).
    typical = daily["n_ba_hours"].rolling(28, min_periods=7).median()
    daily = daily[daily["n_ba_hours"] >= 0.9 * typical.ffill()]
    wk = daily.drop(columns="n_ba_hours").resample("W-FRI").sum(min_count=1)
    wk["grid_days"] = daily["load"].resample("W-FRI").count()
    value_cols = [c for c in wk.columns if c != "grid_days"]
    wk.loc[wk["grid_days"] < 7, value_cols] = float("nan")
    return wk.add_prefix("grid_").rename(columns={"grid_grid_days": "grid_days"})
