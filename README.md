# Gas Storage Nowcast

Nowcast the weekly change in US natural gas storage (EIA Weekly Natural Gas Storage Report, Lower 48, Bcf) from weather and power-grid data, using XGBoost. Then test whether the model's "surprise" moves gas-linked markets.

EIA publishes the change for the week ending Friday *t* on Thursday *t+1*. Weather and power-plant gas burn for that week are already observed by Friday night, so a model can estimate the change about 6 days before the release. The same model with forecast weather gives a 1–2 week-ahead forecast.

## Quick start

```powershell
.\.venv\Scripts\python run.py all        # data -> backtest -> regional -> range -> nowcast -> markets
.\.venv\Scripts\python run.py nowcast    # after `data`, just the live prediction
```

Fresh machine: `python -m venv .venv; .\.venv\Scripts\pip install -r requirements.txt`.

No API keys are needed. Data sources:
- **Weather:** Open-Meteo (archive plus forecast).
- **Storage and Henry Hub prices:** EIA spreadsheets.
- **Power generation by fuel and grid region:** EIA-930 bulk files, about 700 MB on first download.
- **Nuclear outages:** NRC daily Power Reactor Status Reports.
- **Gas rig count:** Baker Hughes data as republished monthly by EIA.
- **LNG exports:** weekly cargo capacity of LNG ships leaving US ports, from EIA's Natural Gas Weekly Update archive (2016 to January 2026) and its replacement, the Weekly Natural Gas Storage Report Supplement.
- **Ensemble weather forecasts:** Open-Meteo ensemble API (GFS 31 members, ECMWF 51 members).
- **Stock prices:** Yahoo Finance via `yfinance`.

Raw data is cached in `data/raw/`. Re-running `data` fetches only new data.

## Layout

| Path | What |
|---|---|
| `nowcast/config.py` | Weather stations (lat/lon, EIA region, demand weight), model parameters, feature switches |
| `nowcast/data_eia.py` | EIA storage and Henry Hub downloads |
| `nowcast/data_weather.py` | Daily city weather from Open-Meteo, cached per city |
| `nowcast/data_grid.py` | EIA-930 hourly grid data → weekly generation by fuel, gas burn by grid region, electricity demand |
| `nowcast/data_supply.py` | NRC nuclear outages and EIA gas rig count |
| `nowcast/data_lng.py` | Weekly LNG export cargo capacity, extracted from EIA weekly reports |
| `nowcast/features.py` | Weekly Sat–Fri aggregation, degree days, anomalies, lags, holidays, grid features |
| `nowcast/weights.py` | City weights: hand-set, EIA-based baseline, or fitted |
| `nowcast/models.py` | Seasonal-naive, ridge, XGBoost, XGBoost-on-ridge-residuals; walk-forward backtest |
| `nowcast/live.py` | Predicting unreported weeks (picks grid or no-grid model, chains storage lags) |
| `nowcast/uncertainty.py` | Range around the production estimate: quantile models of the blend's errors, calibrated |
| `nowcast/ensemble.py` | Ensemble weather → a range for each upcoming week; run log for forecast revisions |
| `nowcast/regional.py` | Per-region storage models and the national/regional blend (production estimate) |
| `nowcast/markets.py` | Report-day event study: storage surprise vs gas-linked stocks |
| `run.py` | CLI: `data`, `weights`, `backtest`, `range`, `nowcast`, `ensemble`, `check`, `regional`, `markets`, `all` |
| `scripts/daily.py` | Daily job: `data` → `check` → `nowcast` → `ensemble`, then commits and pushes `outputs/` |
| `scripts/install_daily_task.ps1` | Registers the daily job in Windows Task Scheduler |
| `outputs/` | Backtest predictions and scores, charts, SHAP summary, latest nowcast, market study |

## Features

- **Weather, week t:** demand-weighted US HDD/CDD/wind/solar; HDD/CDD by EIA region; HDD/CDD per city (24 cities); week-on-week change; anomaly against the same week's average over the prior 5 years.
- **Power grid, week t (EIA-930, from July 2018):**
  - Gas-fired, coal, nuclear, wind and solar generation, plus total electricity demand.
  - Implied power-plant gas burn in Bcf, using a 7.4 MMBtu/MWh heat rate.
  - Gas and renewable shares of generation, and gas burn's week-on-week and year-on-year changes.
  - Weeks before July 2018 are left missing, which XGBoost handles.
- **Gas rigs:** the latest count EIA had published by that Friday, about 2 months behind, plus its 6-month and 1-year changes.
- **LNG exports:** cargo capacity (Bcf) of LNG ships leaving US ports in the Thursday–Wednesday week ending two days before the storage week ends. Also its weekly change and its gap from the previous 4-week average, which catches outages. EIA publishes it on Thursday, so it's known at nowcast time. It closely tracks the actual gas flow to export terminals: 0.91 correlation with EIA's feedgas figure over 2017–2025, ratio ≈ 0.98.
- **Storage, lagged:** last week's change and the one before, the 5-year average change for this week, storage level and its gap to the 5-year average.
- **Price:** Henry Hub last-week average and 4-week change (gas-vs-coal switching).
- **Calendar:** week-of-year sin/cos; Thanksgiving, Christmas, New Year and July 4 flags.

Nuclear outages and grid gas burn by region were tested and dropped (see "Tried and dropped").

Every storage, price, rig and LNG input is lagged or published so that only information available on the Friday of the nowcast week is used. Weather and grid data for the week itself are observed by then.

**Caveat:** EIA revises grid data after first release. The backtest uses today's revised figures, which is slightly kinder than what was available in real time.

## City weights

National and regional degree days are weighted averages of the 24 cities. `WEIGHT_MODE` in `config.py` picks how the weights are set:

- **hand:** the rough weights in `config.CITIES`.
- **prior:** real gas use from EIA state data (5-year average). Heating weights come from residential plus commercial use, and cooling weights from power-plant use. Each state is mapped to the city that stands in for its weather (`STATE_TO_CITIES`).
- **fitted (default):** the prior, adjusted by a regression of the weekly storage change on per-city degree days. Adjustments are shrunk back towards the prior, weights can't go negative, and the shrinkage strength is chosen on the last 2 years of training data. In the backtest the weights are refit at every step using past data only.

`python run.py weights` prints all three side by side. One quirk: the fitted heating weights give Miami about 19%, against a 1% baseline. Miami only has heating degree days in nationwide deep freezes, which bring very large withdrawals (including from wells freezing). So the regression uses Miami as a cold-snap flag. It contributes little to the total because Miami's HDD are usually close to zero.

## Results (walk-forward, 2016 → present, refit every 4 weeks)

**Production estimate = average of the national model and the sum of five regional models** (`run.py regional`).

| Estimate | MAE (Bcf) | MAE winter | MAE summer | vs national: gain, p-value |
|---|---|---|---|---|
| **Blend: ½ national + ½ sum of regions** | **11.02** | 12.33 | 10.11 | **+0.31, p = 0.03** |
| Sum of regional models | 11.27 | 12.51 | 10.40 | +0.06, p = 0.82 |
| National model (xgb_on_ridge, fitted weights) | 11.33 | 12.86 | 10.27 | – |
| 5-year average | 31.36 | 49.85 | 18.60 | – |

Charts: `outputs/backtest_recent_blend_only.png` (EIA actual vs the blend), `outputs/backtest_recent.png` (with the national model and 5-year average for comparison), and `outputs/backtest_recent_national.png`.

Neither the national model nor the regional sum is reliably better than the other. Their errors are only partly correlated, though, so averaging them gives a significant gain. The blend weight is a plain 50/50. Tuning it was tested on the pre-LNG model:
- **With hindsight**, the best split (40% national) beat 50/50 by only 0.009 Bcf. Anything from 30% to 60% scored about the same.
- **Tuned honestly**, choosing the split each step from past weeks only, it did *worse* than 50/50: 11.21 vs 11.12 Bcf over 464 weeks (p = 0.11). The chosen split wandered between 35% and 90%, chasing noise.
- The two models' errors are highly correlated (0.89), so there is little to gain from weighting. This is the usual "forecast combination puzzle": equal weights tend to beat tuned weights out of sample.

National model variants:

| Model | Weights | MAE (Bcf) | RMSE | MAE winter | MAE summer | Bias |
|---|---|---|---|---|---|---|
| xgb_on_ridge | fitted | 11.33 | 14.99 | 12.86 | 10.27 | 0.58 |
| xgb_on_ridge | hand | 11.46 | 15.27 | 12.95 | 10.44 | 0.99 |
| xgb_on_ridge | prior | 11.48 | 15.35 | 12.90 | 10.50 | 0.70 |
| ridge | fitted | 13.38 | 17.41 | 15.01 | 12.26 | 1.63 |
| xgb | fitted | 13.43 | 18.15 | 16.26 | 11.47 | 2.85 |
| ridge | hand | 14.55 | 19.02 | 15.69 | 13.76 | 2.38 |
| seasonal_naive (5-yr avg) | – | 31.36 | 45.18 | 49.85 | 18.60 | 0.71 |

Significance is checked with a week-by-week test of absolute errors (Diebold-Mariano, Newey-West standard errors). A single re-run moves MAE by about ±0.1 from XGBoost randomness alone, so differences under ~0.3 Bcf between configurations are noise unless the test says otherwise.

**Feature-group tests** (`outputs/feature_ablation.csv`). Groups in the model are re-run without it; dropped groups are re-run with it added back. Effect = MAE without the group − MAE with it, so positive means the group helps.

| Group | Status | Effect (Bcf) | p-value | Summer | Winter |
|---|---|---|---|---|---|
| Grid data (EIA-930) | in model | **+0.78** | **<0.001** | +0.95 | +0.54 |
| LNG exports | in model | **+0.45** | **0.007** | +0.46 | +0.44 |
| Rig count | in model | +0.13 | 0.22 | +0.17 | +0.08 |
| Nuclear outages | dropped | −0.13 | 0.18 | −0.18 | −0.07 |
| Regional grid split | dropped | −0.12 | 0.25 | −0.08 | −0.16 |

- **Grid data:** the gain is spread across both seasons. Summer is when power-plant demand is the swing factor weather alone misses; in winter, heating demand dominates and the weather already captures most of it.
- **LNG exports:** most of the gain is structural. Exports grew from almost nothing in 2016 to ~150 Bcf a week, so storage now gains less in a given weather week than history suggests. Without LNG data the model kept expecting pre-export injections: its 2017 bias was +9.4 Bcf a week, against +3.8 with LNG, and the MAE gain that year was 2.8 Bcf. Smaller gains in 2022 (the Freeport LNG outage year) and 2024 (+0.6 each) are the week-to-week outage signal.

| Estimate | MAE without LNG | MAE with LNG | Effect | p-value |
|---|---|---|---|---|
| National model | 11.78 | 11.33 | **+0.45** | **0.007** |
| South Central model | 7.78 | 7.70 | +0.08 | 0.43 |
| Other regions | – | – | within ±0.03 | > 0.5 |
| Sum of regions | 11.50 | 11.27 | +0.24 | 0.09 |
| **Blend** | 11.35 | 11.02 | **+0.33** | **0.02** |

The South Central model gains little from LNG because its own lagged storage figures already track the region's changing level.

**Fitted weights significantly improve the linear model** (MAE 14.5 → 13.4, p = 0.001), **but not the best model.** XGBoost already sees every city individually and largely learns its own weighting. Fitted weights stay the default because the linear base carries predictions in record cold snaps that XGBoost can't extrapolate to. That's a reasoned choice; the backtest doesn't show it is more accurate.

For context, Street consensus misses on this report are typically ~5–10 Bcf, and the consensus also has pipeline flow data.

## Regional models (`run.py regional`)

One model per EIA storage region. Each uses that region's degree days (EIA-based weights) and its own lagged storage figures, plus everything the national model sees. Walk-forward on the same 568 weeks.

| Region | Model MAE | 5-yr avg MAE | Avg weekly change |
|---|---|---|---|
| East | 3.8 | 8.0 | 24.2 |
| Midwest | 3.3 | 8.2 | 27.6 |
| South Central | 7.7 | 16.5 | 22.9 |
| Mountain | 1.4 | 2.2 | 4.7 |
| Pacific | 2.1 | 3.9 | 5.4 |

South Central is the hardest region. Its salt caverns swing with power demand and Gulf Coast LNG exports rather than local weather.

## Range around the estimate (`run.py range`)

The production estimate comes with a range for the same number. It's given as the 10th, 25th, 50th, 75th and 90th percentiles of where EIA's figure is likely to land.
- **The 80% range** (10th to 90th) is the headline.
- **The 50% range** (25th to 75th) is the "likely" band.

Chart: `outputs/backtest_range.png`. Weekly ranges: `outputs/range_backtest.csv`. Scores: `outputs/range_scores.csv`.

**How it works**
- **It learns from the blend's own errors.** The walk-forward backtest gives an honest error (actual − blend) for every week since 2016. Small quantile models learn where that error tends to land from the week's features. These are XGBoost with depth-2 trees, since there are only ~570 errors to learn from. The features are:
  - weather, its anomaly and its change;
  - time of year and holidays;
  - last week's surprise and storage vs normal;
  - LNG changes and the size of the estimate;
  - how far the national and regional models disagree;
  - the blend's recent errors.
- **Recent errors matter most.** The blend's errors come in streaks: each is correlated 0.27 with the error two weeks earlier. Only errors at least 2 weeks old are used, since those are always published by nowcast time. Without them, the quantile models were no better than a fixed seasonal range (pinball loss 4.02 for both).
- **Calibrated each week (conformal).** The band is widened, or narrowed, by whatever would have made it cover 80% (or 50%) of the previous two years of out-of-sample weeks.
- **No-grid weeks get a wider range.** Weeks still on the no-grid models have the range widened by 1.07, the ratio of no-grid to full-grid backtest errors.
- **It covers model error only.** It assumes that week's weather as observed. For weeks still partly forecast, `ensemble` adds the weather spread on top.

**Results.** Walk-forward over 410 weeks, January 2019 to November 2026. 2018 is used only to start the calibration. Widths are in Bcf.

| Method | Pinball loss | In 80% range | In 50% range | 80% width | 50% width | vs seasonal |
|---|---|---|---|---|---|---|
| Seasonal: past errors from the same time of year, calibrated | 4.03 | 81.7% | 52.9% | 39.5 | 20.2 | – |
| Linear quantile regression, calibrated | 3.82 | 82.9% | 53.7% | 36.8 | 18.8 | p = 0.001 |
| **XGBoost quantile, calibrated (production)** | **3.84** | **81.5%** | **52.0%** | **36.9** | **18.4** | **p < 0.001** |

- **Pinball loss** scores all five percentiles at once, rewarding ranges that are both honest and narrow. Lower is better.
- **Both quantile models beat the seasonal range.** They're about 7% narrower at the same coverage, and the linear and XGBoost versions are effectively tied. XGBoost was chosen before the test and kept.
- **Before calibration, every method was overconfident.** Its 80% ranges covered only 73–76%.
- **Coverage is uneven by season.** It's lower in winter (78%) than in summer (84%), because winter's big misses are harder to anticipate.
- **The range can be off-centre.** When recent errors lean one way, the range leans with them. Moving the published estimate itself by the predicted median error wasn't significant (MAE 10.99 → 10.76, p = 0.16), so the estimate is unchanged.
- **Caveat:** the width features use city weights fitted on all weeks, a small look-ahead that affects only the range, not the estimate.

## Tried and dropped

These were built, tested and left out of the model because they showed no measurable gain. The data is still downloaded, and `backtest` re-tests each one by adding it back, so the result can be re-checked as more data comes in. They're listed in `config.EXCLUDED_FEATURE_GROUPS`.

- **Nuclear outages** (NRC daily reactor status, 2009 onwards). Reactor capacity offline, its weekly change, and its gap from the seasonal normal. Effect when added back: −0.03, −0.04 and −0.13 Bcf across three runs, none significant. Nuclear output and gas generation are already in the weekly grid data, which shows the result of an outage directly.
- **Gas burn by grid region** (PJM, MISO, Texas, SPP, Southeast, Florida, Northeast, California, other). Effect +0.07, +0.09 and −0.12 across three runs, none significant. Storage depends on total gas burned, which the national grid figure already gives; where it was burned adds little.
- **Weekly production, Mexico exports and Canada imports.** EIA's Natural Gas Weekly Update published these until it was discontinued in January 2026. Its replacement only covers LNG, prices and storage, so there's no free current source to use them live.

**XGBoost settings: tuned, tested, original settings kept** (`scripts/tune_xgb.py`, results in `outputs/xgb_tuning_summary.txt`).
- **Tuning:** 40 random combinations plus the current settings, each scored by walk-forward MAE of the national model over 2016–2018 only.
  - The best combination used deeper trees and a faster learning rate: depth 6, learning rate 0.095, 249 trees, subsample 0.59.
  - The current settings ranked 6th of 41, at 10.60 vs 10.45.
  - The top six were within 0.15 Bcf of each other, about the size of run-to-run noise.
- **Test:** the winner and the current settings were then compared on 2019 onwards (411 weeks), which tuning never saw.
  - The tuned settings were worse for every estimate: national 12.03 vs 11.57 Bcf (p = 0.03), blend 11.31 vs 11.15 (p = 0.29), and worse in all five regions.
  - The tuning win was luck plus overfitting. Deeper trees learning faster memorised quirks of 2016–2018.
- **Kept:** depth 4, learning rate 0.03, 600 trees. Shallow trees learning slowly suit ~880 weeks of data, especially since XGBoost only corrects the ridge model's leftovers.

**Rig count: kept, though not individually significant.** Its measured effect has been positive in every test: +0.21, +0.06, +0.13 and +0.13 Bcf (p = 0.20–0.72).
- **Dropping it was tried and reversed.** Without it the blend got slightly worse (11.02 → 11.10 Bcf; national 11.33 → 11.46).
- **It supports the LNG signal.** With rigs removed, LNG's measured gain fell from +0.45 (p = 0.007) to +0.38 (p = 0.06). Both track the long-run shift in US supply and demand, and each is clearer when the other is present.
- EIA's copy runs about 2 months behind Baker Hughes' weekly release. A test that pretended each month's count was known immediately gave no improvement (MAE 11.97 vs 11.78 with the real delay, p = 0.16, pre-LNG model). So the delay isn't what limits it.

## Live use

- **`run.py nowcast`** predicts every complete unreported week with the national model, the five regional models and their blend (`combined`, the production estimate), plus its range (`p10`, `p25`, `p75`, `p90`). Each run is appended to `outputs/nowcast_log.csv`.
  - A week with complete grid data uses the full models.
  - A week still in progress uses models trained without grid features, instead of the full models fed blanks.
  - Price and rig inputs not yet known are carried forward from the latest value.
- **`run.py check`** scores every logged prediction once EIA has published that week.
- **`run.py ensemble`** gives a range for each upcoming week. It fetches 31 GFS and 51 ECMWF ensemble members and rebuilds each city's degree days from observed days plus that member's forecast. Each member is run through the blend.
  - **Chart:** `outputs/nowcast_range.png`, redrawn on every run. It shows the last 26 weeks of out-of-sample estimates with their 50% and 80% ranges against EIA actuals, then the upcoming weeks' ranges.
  - **Weather range:** the spread across members.
  - **Total range:** each member's prediction plus draws from the range model for that member's week (see *Range around the estimate*), pooled. Logged as `total_p10` to `total_p90`; `range_method` records which method made the row (runs before Nov 24, 2026 used past errors from the same time of year).
  - Every run is appended to `outputs/ensemble_log.csv`, and the command shows the revision since the previous run.
  - Free sources don't keep archives of old ensemble forecasts, so the history for studying revisions against prices builds up from now on.

**Daily automation.** `scripts/daily.py` runs `data`, `check`, `nowcast` and `ensemble` in that order, then commits `outputs/` and pushes.
- Install it with `powershell -ExecutionPolicy Bypass -File scripts\install_daily_task.ps1 -Time 17:00`. The task is called `GasStorageNowcastDaily`.
- 17:00 UK time is after EIA's 10:30 ET release, so `check` scores that week's report the same day.
- If the PC is off or asleep at 17:00, the job runs as soon as it's back on.
- It only commits on branch `main`, and only files under `outputs/`, so work in progress is never swept into the commit.
- Each run writes a log to `outputs/daily_YYYY-MM-DD.log`. Logs are not tracked in git.
- To run it by hand: `.venv\Scripts\python.exe scripts\daily.py`. Add `--no-push` to commit without pushing, or `--no-commit` to skip git entirely.

## Market linkage (`run.py markets`)

**Surprise** = actual EIA change − our out-of-sample production estimate (the blend). Positive means more gas than expected, which is bearish for gas. For each ticker the study regresses the report-day return on the surprise:
- Stocks use returns relative to SPY. UNG uses its raw return.
- **Placebo check:** the same regression against the day *before* the report.
- **Naive comparison:** the same regression using actual − 5-year average as the surprise.

Results, 568 reports from 2016 to 2026:

| Ticker | What | % move per 10 Bcf surprise | t | Naive surprise t | Placebo t |
|---|---|---|---|---|---|
| **UNG** | Natural gas futures ETF | **−0.19** | **−1.9** | 0.0 | 0.8 |
| EQT / RRC / AR | Gas producers | −0.13 to −0.14 | −1.3 to −1.7 | −0.9 to 0.6 | 0.9 to 2.0 |
| XLU | Utilities | −0.05 | −1.8 | −2.1 | −0.5 |
| LNG, KMI, CF, LYB | LNG exporter, pipelines, fertiliser, chemicals | ≈0 | <0.5 | – | up to 2.0 |

With the LNG-enhanced blend, UNG's t-stat is −1.9, against −2.2 to −2.5 with earlier versions of the model. The size and direction are about the same, so this is within noise, but the market link is now borderline rather than clearly significant. A more accurate storage model doesn't automatically track the market's own expectations more closely.

- **Gas futures react to our surprise.** They move in the expected direction, it's statistically significant, and the placebo is clean. The naive surprise explains nothing, which suggests our nowcast tracks what the market actually expects far better than the 5-year average does.
- **The effect is small.** It explains about 1% of report-day variance in UNG. Close-to-close daily returns include a lot of other news. An intraday window around the 10:30 ET release would isolate the effect, but needs paid intraday data.
- **Gas producers** move the right way but not significantly. Their shares also carry oil, the stock market and company news.
- **The XLU result** is just as strong with the naive surprise, so it isn't about our model. With 9 tickers tested, one borderline |t| ≈ 2 is expected by chance. The borderline placebo t-stats for LNG and KMI (~1.9) are the same warning.

## Ideas / next steps

- **More supply data.** Weekly production and Mexico exports would help, but EIA stopped publishing them weekly in January 2026 and no free current source remains.
- **Forecast-revision study.** Once `ensemble_log.csv` has a few months of runs, test whether changes in the ensemble mean between runs lead gas price moves, and whether the ensemble spread relates to options-implied volatility.
- **Check the live ranges.** After 10–20 weeks of daily runs, compare live coverage of the 80% range with the backtest's 81.5%.
- **New England basis** (Algonquin − Henry Hub) from local weather: a sharper, less crowded weather-to-price target.
- **Second domain.** Reuse the pipeline for an overlooked weather-sensitive sector, or for UK day-ahead demand against National Gas's published forecast.
