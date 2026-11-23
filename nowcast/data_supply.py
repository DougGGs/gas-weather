"""Supply-side and power-system data that weather can't see.

Nuclear outages (NRC daily Power Reactor Status Reports, free, from 1999).
  Each of ~94 US reactors reports its output as % of full power every day.
  When reactors are down (refuelling in spring/autumn, or unplanned trips),
  gas plants usually make up the lost power, so more gas gets burned.
  Units offline = sum over reactors of (100 - power%) / 100, so one reactor
  at 0% counts 1 and two at 50% count 1. Reactors are roughly 1 GW each, so
  this is approximately "GW of nuclear missing". Known daily, in real time.

Gas rig count (Baker Hughes, republished monthly by EIA, free).
  Number of rigs drilling for gas: a slow signal for where production is
  heading 6-12 months out. EIA posts each month about 6-8 weeks after it ends,
  so a month only counts as known from the end of the second month after it.
"""
import time
from datetime import date

import pandas as pd
import requests

from . import config

NRC_YEAR_URL = ("https://www.nrc.gov/documents-reports/document-collections/"
                "events-reports-associated-with/power-reactor-status-reports/{y}/{y}powerstatus.txt")
NRC_LAST365_URL = ("https://www.nrc.gov/reading-rm/doc-collections/event-status/"
                   "reactor-status/powerreactorstatusforlast365days.txt")
EIA_GAS_RIGS_URL = "https://www.eia.gov/dnav/ng/hist_xls/E_ERTRRG_XR0_NUS_Cm.xls"
RIG_PUBLICATION_LAG_MONTHS = 2

NRC_DIR = config.DATA_RAW / "nrc"
NRC_DIR.mkdir(parents=True, exist_ok=True)


def _get(url: str, path, max_age_hours: float | None, refresh: bool):
    """Download to `path` unless a cached copy exists (and is fresh enough)."""
    if path.exists() and not refresh:
        if max_age_hours is None or time.time() - path.stat().st_mtime < max_age_hours * 3600:
            return path
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=120)
            r.raise_for_status()
            path.write_bytes(r.content)
            return path
        except requests.RequestException as e:
            print(f"    retry {url.rsplit('/', 1)[-1]} ({type(e).__name__})")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}")


def _parse_nrc(path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="|", dtype=str)
    d.columns = [c.strip() for c in d.columns]
    d["date"] = pd.to_datetime(d["ReportDt"].str.split().str[0], format="%m/%d/%Y")
    d["power"] = pd.to_numeric(d["Power"], errors="coerce")
    return d[["date", "Unit", "power"]].dropna()


def nuclear_daily(refresh: bool = False) -> pd.DataFrame:
    """Daily units offline and number of reporting reactors."""
    print("Nuclear (NRC):")
    this_year = date.today().year
    frames = []
    for y in range(int(config.WEATHER_START[:4]), this_year):
        # Past years never change: cache forever.
        frames.append(_parse_nrc(_get(NRC_YEAR_URL.format(y=y), NRC_DIR / f"{y}.txt", None, refresh)))
    frames.append(_parse_nrc(_get(NRC_LAST365_URL, NRC_DIR / "last365.txt", 12, refresh)))
    d = pd.concat(frames).drop_duplicates(["date", "Unit"], keep="last")
    daily = d.groupby("date").agg(
        nuc_offline=("power", lambda p: ((100 - p.clip(0, 100)) / 100).sum()),
        nuc_units=("power", "size"),
    )
    print(f"  {daily.index.min().date()} -> {daily.index.max().date()}, "
          f"{int(daily['nuc_units'].iloc[-1])} reactors reporting")
    return daily


def nuclear_weekly(refresh: bool = False) -> pd.DataFrame:
    daily = nuclear_daily(refresh)
    wk = daily.resample("W-FRI").agg({"nuc_offline": "mean", "nuc_units": "mean"})
    wk["nuc_days"] = daily["nuc_offline"].resample("W-FRI").count()
    return wk


def gas_rigs_weekly(refresh: bool = False) -> pd.Series:
    """Latest gas rig count that had been published by each Friday."""
    path = _get(EIA_GAS_RIGS_URL, config.DATA_RAW / "eia_gas_rigs_monthly.xls", 24 * 7, refresh)
    d = pd.read_excel(path, sheet_name="Data 1", header=2, engine="calamine")
    d.columns = ["date", "rigs"]
    d = d.dropna()
    # Month M becomes known at the end of month M + lag.
    known_from = (pd.to_datetime(d["date"]).dt.to_period("M") + RIG_PUBLICATION_LAG_MONTHS).dt.to_timestamp(how="end")
    s = pd.Series(d["rigs"].astype(float).to_numpy(), index=known_from.dt.normalize())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    print(f"Gas rigs (EIA/Baker Hughes): latest month {pd.to_datetime(d['date']).max():%b %Y}, {s.iloc[-1]:.0f} rigs")
    return s.rename("gas_rigs")
