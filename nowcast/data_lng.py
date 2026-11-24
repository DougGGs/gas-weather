"""Weekly US LNG exports: cargo capacity of LNG ships leaving US ports.

LNG exports are ~15-17 Bcf/d (110-150 Bcf a week), nearly all from Gulf
Coast terminals, so week-to-week swings (terminal outages, fog closing ship
channels, maintenance) go straight into South Central storage.

Source: EIA, from Bloomberg shipping data, published every Thursday for the
week ending the day before (Thursday-Wednesday):
  * Natural Gas Weekly Update (NGWU) archive, 2016 - Jan 2026 (discontinued),
  * Weekly Natural Gas Storage Report Supplement, Jan 2026 onwards.
The figure is given in a sentence whose wording has changed over time, e.g.
  "...with a combined LNG-carrying capacity of 105 billion cubic feet departed..."
  "The LNG-carrying capacity of vessels departing U.S. ports was 144 Bcf..."
  "134 Bcf of total LNG-carrying capacity departed U.S. ports..."

Also extracted from the NGWU (until Jan 2026 only, so NOT a model input):
LNG feedgas ("LNG pipeline receipts", Bcf/d), used to check that ship
departures track the actual flow of gas to the terminals.

Timing: the week ending Wednesday W is published Thursday W+1, before the
storage week ending Friday W+2 is over, so it's known at nowcast time.
Pages are cached forever in data/raw/lng/ (past editions never change).
"""
import html
import json
import re
import time
from datetime import date

import pandas as pd
import requests

from . import config

NGWU_INDEX = "https://www.eia.gov/naturalgas/weekly/includes/archive.php"
NGWU_PAGE = "https://www.eia.gov/naturalgas/weekly/archivenew_ngwu/{y}/{md}/"
SUPP_BASE = "https://www.eia.gov/naturalgas/weekly/supplement"
SUPP_DATES = SUPP_BASE + "/content/release_dates.json"
SUPP_PAGE = SUPP_BASE + "/archive/{y}/{m}/{d}/content/bullets_lng_1.html"
SUPP_LATEST = SUPP_BASE + "/content/bullets_lng_1.html"

FIRST_EXPORT_RELEASE = pd.Timestamp("2016-02-25")  # Sabine Pass's first cargo: Feb 24, 2016
NGWU_START = pd.Timestamp("2016-01-01")
LNG_DIR = config.DATA_RAW / "lng"
LNG_DIR.mkdir(parents=True, exist_ok=True)

_NUM = r"(\d+(?:\.\d+)?)\s*(?:Bcf|billion cubic feet)"
_FEEDGAS = re.compile(r"LNG pipeline receipts\)?\s*(?:averaged|were|was)\s*(\d+(?:\.\d+)?)\s*Bcf/d", re.I)


def _get(url: str, path, max_age_hours: float | None = None) -> str | None:
    """Cached GET; returns text, or None if the page doesn't exist."""
    if path.exists() and (max_age_hours is None
                          or time.time() - path.stat().st_mtime < max_age_hours * 3600):
        return path.read_text(encoding="utf-8", errors="replace")
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            path.write_text(r.text, encoding="utf-8")
            time.sleep(0.5)  # be polite to eia.gov
            return r.text
        except requests.RequestException as e:
            print(f"    retry {url} ({type(e).__name__})")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Could not download {url}")


def _text(raw: str) -> str:
    t = re.sub(r"(?s)<(script|style).*?</\1>", " ", raw)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", t)))


def _capacity(text: str) -> float | None:
    """The Bcf figure nearest the first mention of LNG-carrying capacity."""
    i = text.find("LNG-carrying capacity")
    if i < 0:
        return None
    start = max(0, i - 80)
    window = text[start: i + 160]
    centre = i - start
    nums = []
    for m in re.finditer(_NUM, window):
        # "up 16 Bcf" / "down 22 Bcf" / "by 3 Bcf" are week-on-week changes, not the level.
        if re.search(r"\b(up|down|by|higher|lower)\s*$", window[max(0, m.start() - 8): m.start()], re.I):
            continue
        nums.append((abs(m.start() - centre), float(m.group(1))))
    return min(nums)[1] if nums else None


def _wednesday_before(release: pd.Timestamp) -> pd.Timestamp:
    d = release - pd.Timedelta(days=1)
    return d - pd.Timedelta(days=(d.weekday() - 2) % 7)


def _ngwu_rows(refresh: bool) -> list[dict]:
    index = _get(NGWU_INDEX, LNG_DIR / "ngwu_index.html", None if not refresh else 0)
    rows = []
    for y, md in sorted(set(re.findall(r"archivenew_ngwu/(\d{4})/(\d\d_\d\d)", index))):
        release = pd.Timestamp(f"{y}-{md.replace('_', '-')}")
        if release < NGWU_START:
            continue
        raw = _get(NGWU_PAGE.format(y=y, md=md), LNG_DIR / f"ngwu_{y}_{md}.html")
        if raw is None:
            continue
        text = _text(raw)
        cap = _capacity(text)
        if cap is None and release < FIRST_EXPORT_RELEASE:
            cap = 0.0
        fg = _FEEDGAS.search(text)
        rows.append({"release": release, "week_end_wed": _wednesday_before(release),
                     "lng_capacity": cap, "lng_feedgas_bcfd": float(fg.group(1)) if fg else None,
                     "source": "ngwu"})
    return rows


def _supplement_rows(refresh: bool) -> list[dict]:
    meta = json.loads(_get(SUPP_DATES, LNG_DIR / "supp_release_dates.json", 12 if not refresh else 0))
    rows = []
    pubs = [{"release-date": pd.Timestamp(meta["release-date"]).strftime("%Y-%m-%d"),
             "data-week-ending": pd.Timestamp(meta["data-week-ending"]).strftime("%Y-%m-%d"),
             "latest": True}] + meta["past-publications"]
    for p in pubs:
        rel, wk = pd.Timestamp(p["release-date"]), pd.Timestamp(p["data-week-ending"])
        if p.get("latest"):
            raw = _get(SUPP_LATEST, LNG_DIR / f"supp_{rel:%Y_%m_%d}.html", 12)
        else:
            raw = _get(SUPP_PAGE.format(y=f"{rel:%Y}", m=f"{rel:%m}", d=f"{rel:%d}"),
                       LNG_DIR / f"supp_{rel:%Y_%m_%d}.html")
        if raw is None:
            continue
        rows.append({"release": rel, "week_end_wed": wk, "lng_capacity": _capacity(_text(raw)),
                     "lng_feedgas_bcfd": None, "source": "supplement"})
    return rows


def lng_weekly(refresh: bool = False) -> pd.DataFrame:
    """Weekly LNG cargo capacity (Bcf), indexed by the storage week (ending Friday)
    whose nowcast it can inform: the Wednesday-ending week + 2 days."""
    print("LNG exports (EIA weekly):")
    d = pd.DataFrame(_ngwu_rows(refresh) + _supplement_rows(refresh))
    d = d.sort_values("release").drop_duplicates("week_end_wed", keep="last")
    d["storage_week"] = d["week_end_wed"] + pd.Timedelta(days=2)
    out = d.set_index("storage_week")[["lng_capacity", "lng_feedgas_bcfd", "source", "release"]]
    found = out["lng_capacity"].notna()
    print(f"  {len(out)} editions, capacity found in {found.sum()}, "
          f"latest week ending {d['week_end_wed'].max().date()}: {out['lng_capacity'].iloc[-1]:.0f} Bcf")
    return out
