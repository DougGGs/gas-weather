"""EIA downloads: weekly storage and Henry Hub spot price."""
import time

import pandas as pd
import requests

from . import config


def _download(url: str, name: str, refresh: bool, max_age_hours: float = 12) -> "Path":
    path = config.DATA_RAW / name
    fresh = path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600
    if fresh and not refresh:
        return path
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0 (research script)"})
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def _read_eia_xls(path) -> pd.Series:
    df = pd.read_excel(path, sheet_name="Data 1", header=2, engine="calamine")
    df = df.iloc[:, :2]
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna().set_index("date")["value"].astype(float).sort_index()


def load_storage(refresh: bool = False) -> pd.Series:
    """Lower-48 working gas in storage, Bcf, indexed by week-ending Friday."""
    s = _read_eia_xls(_download(config.EIA_STORAGE_URL, "eia_storage_weekly.xls", refresh))
    s.name = "storage_bcf"
    return s


def load_henry_hub_weekly(refresh: bool = False) -> pd.Series:
    """Henry Hub spot, weekly mean over the same Sat-Fri weeks as storage."""
    d = _read_eia_xls(_download(config.EIA_HENRY_HUB_URL, "eia_henry_hub_daily.xls", refresh))
    w = d.resample("W-FRI").mean()
    w.name = "henry_hub"
    return w
