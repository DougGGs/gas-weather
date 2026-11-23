"""Daily weather per city from Open-Meteo, cached as parquet.

History comes from the archive API (reanalysis). The last ~week, plus the
next 7 days, comes from the forecast API so the current and next storage
weeks can be nowcast/forecast. Rows from the forecast API carry
`is_forecast = 1` when the date is today or later.
"""
import time
from datetime import date, timedelta

import pandas as pd
import requests

from . import config

CACHE_DIR = config.DATA_RAW / "weather"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
ARCHIVE_LAG_DAYS = 7  # archive can be revised/incomplete for the latest days


def _get(url: str, params: dict, retries: int = 6) -> dict:
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as e:
            wait = 10 * (attempt + 1)
            print(f"  network error ({type(e).__name__}), retrying in {wait}s")
            time.sleep(wait)
            continue
        if r.status_code == 429:  # rate limited: back off and retry
            wait = 30 * (attempt + 1)
            print(f"  rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts: {url}")


def _frame(js: dict) -> pd.DataFrame:
    d = pd.DataFrame(js["daily"])
    d["time"] = pd.to_datetime(d["time"])
    return d.set_index("time")


def _base_params(lat, lon) -> dict:
    return dict(
        latitude=lat, longitude=lon,
        daily=",".join(config.WEATHER_VARS),
        temperature_unit="fahrenheit", wind_speed_unit="mph",
        timezone="auto",
    )


def _fetch_archive(lat, lon, start: date, end: date) -> pd.DataFrame:
    chunks = []
    cur = start
    while cur <= end:  # ~3-year chunks keep each request's weight modest
        stop = min(end, date(cur.year + 2, 12, 31))
        p = _base_params(lat, lon) | dict(start_date=cur.isoformat(), end_date=stop.isoformat())
        chunks.append(_frame(_get(config.OPEN_METEO_ARCHIVE, p)))
        time.sleep(3)
        cur = stop + timedelta(days=1)
    return pd.concat(chunks) if chunks else pd.DataFrame()


def _fetch_recent(lat, lon) -> pd.DataFrame:
    p = _base_params(lat, lon) | dict(past_days=ARCHIVE_LAG_DAYS + 7, forecast_days=8)
    return _frame(_get(config.OPEN_METEO_FORECAST, p))


def city_daily(name: str, refresh: bool = False) -> pd.DataFrame:
    lat, lon, _, _ = config.CITIES[name]
    path = CACHE_DIR / f"{name}.parquet"
    today = date.today()
    archive_end = today - timedelta(days=ARCHIVE_LAG_DAYS)

    hist = pd.read_parquet(path) if path.exists() and not refresh else pd.DataFrame()
    if not hist.empty:
        hist = hist.dropna(how="all")
        last = hist.index.max().date()
    else:
        last = date.fromisoformat(config.WEATHER_START) - timedelta(days=1)

    if last < archive_end:
        print(f"  {name}: archive {last + timedelta(days=1)} -> {archive_end}")
        new = _fetch_archive(lat, lon, last + timedelta(days=1), archive_end)
        hist = pd.concat([hist, new])
        hist = hist[~hist.index.duplicated(keep="last")].sort_index()
        hist.to_parquet(path)

    recent = _fetch_recent(lat, lon)
    recent = recent[recent.index > pd.Timestamp(archive_end)]
    out = pd.concat([hist[hist.index <= pd.Timestamp(archive_end)], recent]).sort_index()
    out["is_forecast"] = (out.index >= pd.Timestamp(today)).astype(int)
    return out


def load_all(refresh: bool = False) -> dict[str, pd.DataFrame]:
    print("Weather:")
    return {name: city_daily(name, refresh) for name in config.CITIES}
