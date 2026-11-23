"""Project-wide settings: paths, weather stations, model parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
for _p in (DATA_RAW, DATA_PROC, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)

# --- Data sources (no API keys needed) -------------------------------------
# EIA weekly Lower-48 working gas in storage (Bcf), week ending Friday.
EIA_STORAGE_URL = "https://www.eia.gov/dnav/ng/hist_xls/NW2_EPG0_SWO_R48_BCFw.xls"
# EIA Henry Hub daily spot price ($/MMBtu).
EIA_HENRY_HUB_URL = "https://www.eia.gov/dnav/ng/hist_xls/RNGWHHDd.xls"

OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST = "https://api.open-meteo.com/v1/forecast"

WEATHER_START = "2009-10-01"  # a little before the first storage week, for lags
WEATHER_VARS = ["temperature_2m_mean", "wind_speed_10m_max", "shortwave_radiation_sum"]
HDD_BASE_F = 65.0

# --- Weather stations -------------------------------------------------------
# name: (lat, lon, EIA storage region, weight)
# Weights are a rough proxy for gas demand that the city's weather drives:
# heating load (res/comm), plus power burn for hot southern/western metros.
# They're a starting point; tune them or fit them from the data.
CITIES = {
    "new_york":      (40.71, -74.01, "East", 12),
    "boston":        (42.36, -71.06, "East", 4),
    "philadelphia":  (39.95, -75.17, "East", 5),
    "pittsburgh":    (40.44, -80.00, "East", 3),
    "washington_dc": (38.90, -77.04, "East", 3),
    "atlanta":       (33.75, -84.39, "East", 3),
    "miami":         (25.76, -80.19, "East", 2),
    "chicago":       (41.88, -87.63, "Midwest", 10),
    "detroit":       (42.33, -83.05, "Midwest", 6),
    "columbus":      (39.96, -83.00, "Midwest", 4),
    "indianapolis":  (39.77, -86.16, "Midwest", 3),
    "minneapolis":   (44.98, -93.27, "Midwest", 4),
    "milwaukee":     (43.04, -87.91, "Midwest", 3),
    "st_louis":      (38.63, -90.20, "Midwest", 3),
    "kansas_city":   (39.10, -94.58, "South Central", 2),
    "houston":       (29.76, -95.37, "South Central", 6),
    "dallas":        (32.78, -96.80, "South Central", 5),
    "oklahoma_city": (35.47, -97.52, "South Central", 2),
    "denver":        (39.74, -104.99, "Mountain", 3),
    "salt_lake":     (40.76, -111.89, "Mountain", 2),
    "phoenix":       (33.45, -112.07, "Mountain", 2),
    "los_angeles":   (34.05, -118.24, "Pacific", 7),
    "san_francisco": (37.77, -122.42, "Pacific", 3),
    "seattle":       (47.61, -122.33, "Pacific", 2),
}

# Add per-city weekly HDD/CDD columns as features (lots of weather, few rows:
# XGBoost copes, but compare with this switched off).
CITY_LEVEL_FEATURES = True

# Add EIA-930 power-sector features (gas burn, wind/solar/coal output, load).
# Available from July 2018; earlier weeks are left missing for XGBoost.
USE_GRID_FEATURES = True
# Feature groups tried and dropped: no measurable gain in the backtest (see
# README "Tried and dropped"). Data is still built so `backtest` can re-test them.
EXCLUDED_FEATURE_GROUPS = ("nuclear", "gridreg")

# --- Modelling ----------------------------------------------------------------
BACKTEST_START = "2016-01-01"
# How cities are weighted into national/regional degree days: "hand", "prior"
# (EIA state gas use) or "fitted" (prior adjusted by regression). See weights.py.
WEIGHT_MODE = "fitted"
REFIT_EVERY_WEEKS = 4

XGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    objective="reg:squarederror",
    n_jobs=-1,
    random_state=42,
)
