"""City weights used to combine per-city degree days into regional/national ones.

Three modes:
  hand    the hand-set weights in config.CITIES
  prior   real-world gas use from EIA state data (5-year average). Each state's
          use is assigned to the city (or cities) that represent its weather.
          Heating weights = residential + commercial use (mostly space heating).
          Cooling weights = power-plant use (mostly air-conditioning load).
  fitted  the prior, adjusted by a regression of the weekly storage change on
          per-city degree days. The adjustment is shrunk back toward the prior
          (so the data must earn every change) and weights can't go negative.
          The shrinkage strength is picked on the last 2 years of training data.
"""
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from . import config
from .data_eia import _download

EIA_STATE_URL = "https://www.eia.gov/dnav/ng/xls/NG_CONS_SUM_A_EPG0_{code}_MMCF_A.xls"
# VRS residential, VCS commercial, VEU electric power

# Which city's weather stands in for each state (shares sum to 1 per state).
STATE_TO_CITIES = {
    "New York": {"new_york": 1}, "New Jersey": {"new_york": .7, "philadelphia": .3},
    "Connecticut": {"new_york": 1},
    "Massachusetts": {"boston": 1}, "Rhode Island": {"boston": 1}, "New Hampshire": {"boston": 1},
    "Vermont": {"boston": 1}, "Maine": {"boston": 1},
    "Pennsylvania": {"philadelphia": .5, "pittsburgh": .5}, "Delaware": {"philadelphia": 1},
    "West Virginia": {"pittsburgh": 1},
    "District of Columbia": {"washington_dc": 1}, "Maryland": {"washington_dc": 1},
    "Virginia": {"washington_dc": 1},
    "Georgia": {"atlanta": 1}, "South Carolina": {"atlanta": 1}, "North Carolina": {"atlanta": 1},
    "Alabama": {"atlanta": 1}, "Tennessee": {"atlanta": .5, "indianapolis": .5},
    "Mississippi": {"atlanta": .5, "houston": .5},
    "Florida": {"miami": 1},
    "Illinois": {"chicago": .85, "st_louis": .15}, "Michigan": {"detroit": 1},
    "Ohio": {"columbus": 1}, "Kentucky": {"columbus": 1}, "Indiana": {"indianapolis": 1},
    "Minnesota": {"minneapolis": 1}, "North Dakota": {"minneapolis": 1},
    "South Dakota": {"minneapolis": 1}, "Iowa": {"minneapolis": .5, "st_louis": .5},
    "Wisconsin": {"milwaukee": 1},
    "Missouri": {"st_louis": .5, "kansas_city": .5}, "Kansas": {"kansas_city": 1},
    "Nebraska": {"kansas_city": 1},
    "Texas": {"houston": .5, "dallas": .5}, "Louisiana": {"houston": 1},
    "Arkansas": {"dallas": .5, "st_louis": .5},
    "Oklahoma": {"oklahoma_city": 1}, "New Mexico": {"oklahoma_city": .5, "denver": .5},
    "Colorado": {"denver": 1}, "Wyoming": {"denver": 1}, "Montana": {"denver": .5, "salt_lake": .5},
    "Utah": {"salt_lake": 1}, "Idaho": {"salt_lake": 1},
    "Arizona": {"phoenix": 1}, "Nevada": {"phoenix": .7, "salt_lake": .3},
    "California": {"los_angeles": .6, "san_francisco": .4},
    "Washington": {"seattle": 1}, "Oregon": {"seattle": 1},
}

CITY_NAMES = list(config.CITIES)
CONTROL_COLS = ["chg_lag1", "chg_seasonal_norm", "woy_sin", "woy_cos",
                "hol_christmas", "hol_thanksgiving"]
LAMBDAS = np.logspace(-2, 3, 11)
VALIDATION_WEEKS = 104


def _state_use(code: str, years: int = 5) -> pd.Series:
    path = _download(EIA_STATE_URL.format(code=code), f"eia_state_{code}.xls",
                     refresh=False, max_age_hours=24 * 30)
    d = pd.read_excel(path, sheet_name="Data 1", header=2, engine="calamine")
    # Column names come as "Ohio Natural Gas ..." or "... in Ohio (MMcf)".
    rename = {}
    for col in d.columns:
        for state in STATE_TO_CITIES:
            if (col.startswith(state + " ") or f" in {state} (" in col
                    or f" in the {state} (" in col):
                rename[col] = state
    d = d[list(rename)].rename(columns=rename)
    # A state with no reported use (e.g. DC power plants) counts as zero.
    return d.apply(lambda s: s.dropna().tail(years).mean()).fillna(0.0)


def _to_cities(state_use: pd.Series) -> pd.Series:
    missing = set(STATE_TO_CITIES) - set(state_use.index)
    if missing:
        raise ValueError(f"EIA data missing states: {sorted(missing)}")
    w = pd.Series(0.0, index=CITY_NAMES)
    for state, shares in STATE_TO_CITIES.items():
        for city, share in shares.items():
            w[city] += state_use[state] * share
    return w / w.sum()


def hand_weights() -> tuple[pd.Series, pd.Series]:
    w = pd.Series({n: v[3] for n, v in config.CITIES.items()}, dtype=float)
    return w / w.sum(), w / w.sum()


def prior_weights() -> tuple[pd.Series, pd.Series]:
    heat = _state_use("VRS") + _state_use("VCS")
    power = _state_use("VEU")
    return _to_cities(heat), _to_cities(power)


def _city_matrix(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    return df[[f"city_{n}_{kind}" for n in CITY_NAMES]]


def _solve(H, C, Xc, y, theta0, lam):
    """min ||y - [H C] theta - Xc gamma||^2 + lam*n*||theta - theta0||^2,
    theta <= 0 (more degree days can only mean more withdrawal / less injection)."""
    n, k = len(y), H.shape[1] + C.shape[1]
    A = np.vstack([
        np.hstack([H, C, Xc]),
        np.hstack([np.sqrt(lam * n) * np.eye(k), np.zeros((k, Xc.shape[1]))]),
    ])
    b = np.concatenate([y, np.sqrt(lam * n) * theta0])
    lb = np.concatenate([np.full(k, -np.inf), np.full(Xc.shape[1], -np.inf)])
    ub = np.concatenate([np.zeros(k), np.full(Xc.shape[1], np.inf)])
    return lsq_linear(A, b, bounds=(lb, ub), method="bvls").x


def fit_weights(train: pd.DataFrame, prior: tuple[pd.Series, pd.Series]) -> tuple[pd.Series, pd.Series]:
    city_cols = [f"city_{n}_{k}" for k in ("hdd", "cdd") for n in CITY_NAMES]
    d = train.dropna(subset=["target", *CONTROL_COLS, *city_cols])
    H, C = _city_matrix(d, "hdd"), _city_matrix(d, "cdd")
    sd_h, sd_c = H.std().replace(0, 1), C.std().replace(0, 1)
    Hz, Cz = (H / sd_h).to_numpy(), (C / sd_c).to_numpy()
    Xc = np.column_stack([d[CONTROL_COLS].to_numpy(), np.ones(len(d))])
    y = d["target"].to_numpy()

    # Scale the prior into regression units: one coefficient each for the
    # prior-weighted national HDD and CDD, then spread across cities.
    ph, pc = prior
    base = np.column_stack([H.to_numpy() @ ph.to_numpy(), C.to_numpy() @ pc.to_numpy(), Xc])
    coef = np.linalg.lstsq(base, y, rcond=None)[0]
    bh, bc = min(coef[0], 0.0), min(coef[1], 0.0)
    theta0 = np.concatenate([bh * ph.to_numpy() * sd_h.to_numpy(),
                             bc * pc.to_numpy() * sd_c.to_numpy()])

    # Pick shrinkage on the most recent 2 years of the training window.
    split = len(y) - VALIDATION_WEEKS
    best_lam, best_err = LAMBDAS[-1], np.inf
    for lam in LAMBDAS:
        sol = _solve(Hz[:split], Cz[:split], Xc[:split], y[:split], theta0, lam)
        pred = np.column_stack([Hz[split:], Cz[split:], Xc[split:]]) @ sol
        err = np.mean(np.abs(pred - y[split:]))
        if err < best_err:
            best_lam, best_err = lam, err
    sol = _solve(Hz, Cz, Xc, y, theta0, best_lam)

    k = len(CITY_NAMES)
    wh = pd.Series(-sol[:k] / sd_h.to_numpy(), index=CITY_NAMES)
    wc = pd.Series(-sol[k:2 * k] / sd_c.to_numpy(), index=CITY_NAMES)
    wh = wh / wh.sum() if wh.sum() > 0 else ph
    wc = wc / wc.sum() if wc.sum() > 0 else pc
    wh.attrs["lambda"] = best_lam
    return wh, wc


def get_weights(mode: str, train: pd.DataFrame | None = None, prior=None):
    if mode == "hand":
        return hand_weights()
    prior = prior or prior_weights()
    if mode == "prior":
        return prior
    if mode == "fitted":
        return fit_weights(train, prior)
    raise ValueError(mode)
