# Gas Storage Nowcast

Nowcast the weekly change in US natural gas storage (EIA Weekly Natural Gas Storage Report, Lower 48, Bcf) from weather and power-grid data, using XGBoost. Then test whether the model's "surprise" moves gas-linked markets.

EIA publishes the change for the week ending Friday *t* on Thursday *t+1*. Weather and power-plant gas burn for that week are already observed by Friday night, so a model can estimate the change about 6 days before the release. The same model with forecast weather gives a 1–2 week-ahead forecast.

## Quick start

```powershell
.\.venv\Scripts\python run.py all        # data -> backtest -> nowcast -> markets
.\.venv\Scripts\python run.py nowcast    # after `data`, just the live prediction
```

Fresh machine: `python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt`.

No API keys are needed. Data sources:
- **Weather:** Open-Meteo (archive plus forecast).
- **Storage and Henry Hub prices:** EIA spreadsheets.
- **Power generation by fuel:** EIA-930 bulk files, about 700 MB on first download.
- **Stock prices:** Yahoo Finance via `yfinance`.

Raw data is cached in `data/raw/`. Re-running `data` fetches only new data.

## Layout

| Path | What |
|---|---|
| `nowcast/config.py` | Weather stations (lat/lon, EIA region, demand weight), model parameters, feature switches |
| `nowcast/data_eia.py` | EIA storage and Henry Hub downloads |
| `nowcast/data_weather.py` | Daily city weather from Open-Meteo, cached per city |
| `nowcast/data_grid.py` | EIA-930 hourly grid data → weekly generation by fuel and electricity demand |
| `nowcast/features.py` | Weekly Sat–Fri aggregation, degree days, anomalies, lags, holidays, grid features |
| `nowcast/weights.py` | City weights: hand-set, EIA-based baseline, or fitted |
| `nowcast/models.py` | Seasonal-naive, ridge, XGBoost, XGBoost-on-ridge-residuals; walk-forward backtest |
| `nowcast/markets.py` | Report-day event study: storage surprise vs gas-linked stocks |
| `run.py` | CLI: `data`, `weights`, `backtest`, `nowcast`, `markets`, `all` |
| `outputs/` | Backtest predictions and scores, charts, SHAP summary, latest nowcast, market study |

## Features (93)

- **Weather, week t:** demand-weighted US HDD/CDD/wind/solar; HDD/CDD by EIA region; HDD/CDD per city (24 cities); week-on-week change; anomaly against the same week's average over the prior 5 years.
- **Power grid, week t (EIA-930, from July 2018):**
  - Gas-fired, coal, nuclear, wind and solar generation, plus total electricity demand.
  - Implied power-plant gas burn in Bcf, using a 7.4 MMBtu/MWh heat rate.
  - Gas and renewable shares of generation, and gas burn's week-on-week and year-on-year changes.
  - Weeks before July 2018 are left missing, which XGBoost handles.
- **Storage, lagged:** last week's change and the one before, the 5-year average change for this week, storage level and its gap to the 5-year average.
- **Price:** Henry Hub last-week average and 4-week change (gas-vs-coal switching).
- **Calendar:** week-of-year sin/cos; Thanksgiving, Christmas, New Year and July 4 flags.

Every storage and price input is lagged so that only information available on the Friday of the nowcast week is used. Weather and grid data for the week itself are observed by then.

**Caveat:** EIA revises grid data after first release. The backtest uses today's revised figures, which is slightly kinder than what was available in real time.

## City weights

National and regional degree days are weighted averages of the 24 cities. `WEIGHT_MODE` in `config.py` picks how the weights are set:

- **hand:** the rough weights in `config.CITIES`.
- **prior:** real gas use from EIA state data (5-year average). Heating weights come from residential plus commercial use, and cooling weights from power-plant use. Each state is mapped to the city that stands in for its weather (`STATE_TO_CITIES`).
- **fitted (default):** the prior, adjusted by a regression of the weekly storage change on per-city degree days. Adjustments are shrunk back towards the prior, weights can't go negative, and the shrinkage strength is chosen on the last 2 years of training data. In the backtest the weights are refit at every step using past data only.

`python run.py weights` prints all three side by side. One quirk: the fitted heating weights give Miami about 19%, against a 1% baseline. Miami only has heating degree days in nationwide deep freezes, which bring very large withdrawals (including from wells freezing). So the regression uses Miami as a cold-snap flag. It contributes little to the total because Miami's HDD are usually close to zero.

## Results (walk-forward, 2016 → present, refit every 4 weeks)

| Model | Weights | MAE (Bcf) | RMSE | MAE winter | MAE summer | Bias |
|---|---|---|---|---|---|---|
| xgb_on_ridge | fitted | **11.8** | **15.5** | 13.6 | 10.6 | 1.6 |
| xgb_on_ridge | hand | 12.0 | 15.8 | 13.6 | 10.8 | 2.0 |
| ridge | fitted | 13.4 | 17.4 | 15.0 | 12.3 | 1.6 |
| xgb | fitted | 13.9 | 18.9 | 17.5 | 11.3 | 3.6 |
| ridge | hand | 14.6 | 19.0 | 15.7 | 13.8 | 2.4 |
| seasonal_naive (5-yr avg) | – | 31.4 | 45.2 | 49.9 | 18.6 | 0.7 |

Significance is checked with a week-by-week test of absolute errors (Diebold-Mariano, Newey-West standard errors). Differences under ~0.3 Bcf MAE between configurations are noise.

**Grid features significantly improve the best model.**

| Period | MAE without grid | MAE with grid | p-value | Weeks better |
|---|---|---|---|---|
| All weeks | 12.42 | 11.84 | 0.001 | 58% |
| 2019+ summer | 11.55 | 10.69 | 0.003 | – |
| 2019+ winter | 13.73 | 13.24 | 0.16 (not significant) | – |

The gain is concentrated in summer, when power-plant demand is the swing factor that weather alone misses. In winter, heating demand dominates and the weather already captures it.

**Fitted weights significantly improve the linear model** (MAE 14.5 → 13.4, p = 0.001), **but not the best model.** Before grid features were added, the best model moved 12.47 → 12.42 with p = 0.84. XGBoost already sees every city individually and largely learns its own weighting. Fitted weights stay the default because the linear base carries predictions in record cold snaps that XGBoost can't extrapolate to. That's a reasoned choice; the backtest doesn't show it is more accurate.

`xgb_on_ridge` performs best. A linear degree-day model sets the baseline and XGBoost learns the residual. For context, Street consensus misses on this report are typically ~5–10 Bcf, and the consensus also has pipeline flow data.

## Market linkage (`run.py markets`)

**Surprise** = actual EIA change − our out-of-sample nowcast. Positive means more gas than expected, which is bearish for gas. For each ticker the study regresses the report-day return on the surprise:
- Stocks use returns relative to SPY. UNG uses its raw return.
- **Placebo check:** the same regression against the day *before* the report.
- **Naive comparison:** the same regression using actual − 5-year average as the surprise.

Results, 568 reports from 2016 to 2026:

| Ticker | What | % move per 10 Bcf surprise | t | Naive surprise t | Placebo t |
|---|---|---|---|---|---|
| **UNG** | Natural gas futures ETF | **−0.22** | **−2.5** | 0.0 | 0.7 |
| EQT / RRC / AR | Gas producers | −0.09 to −0.11 | −1.0 to −1.2 | – | – |
| XLU | Utilities | −0.06 | −2.0 | −2.1 | 0.0 |
| LNG, KMI, CF, LYB | LNG exporter, pipelines, fertiliser, chemicals | ≈0 | <0.5 | – | – |

- **Gas futures react to our surprise.** They move in the expected direction, it's statistically significant, and the placebo is clean. The naive surprise explains nothing, which suggests our nowcast tracks what the market actually expects far better than the 5-year average does.
- **The effect is small.** It explains about 1% of report-day variance in UNG. Close-to-close daily returns include a lot of other news. An intraday window around the 10:30 ET release would isolate the effect, but needs paid intraday data.
- **Gas producers** move the right way but not significantly. Their shares also carry oil, the stock market and company news.
- **The XLU result** is just as strong with the naive surprise, so it isn't about our model. With 9 tickers tested, one borderline |t| ≈ 2 is expected by chance. The borderline placebo t-stats for LNG and KMI (~1.9) are the same warning.

## Ideas / next steps

- **Regional grid detail.** Texas (ERCOT) and PJM gas burn separately, and regional storage nowcasts for EIA's 5 regions.
- **Add more supply and demand data.** LNG feedgas, Mexico exports and dry gas production would explain the remaining summer residuals.
- **Ensemble weather** for forward weeks, giving a range instead of a point forecast.
- **Tune hyperparameters** with time-series CV, and add quantile models for prediction intervals.
- **New England basis** (Algonquin − Henry Hub) from local weather: a sharper, less crowded weather-to-price target.
- **Second domain.** Reuse the pipeline for an overlooked weather-sensitive sector, or for UK day-ahead demand against National Gas's published forecast.
