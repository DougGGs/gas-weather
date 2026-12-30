# Live test: stated in advance

Written and committed on **25 November 2026, 09:55 GMT**. That is before EIA released its figure for the first week in the test, the week ending 20 November 2026, due 15:30 GMT the same day. The git commit timestamp and the tag `live-test-v1` record that this was fixed before any live result was known.

## What is being tested

The live estimates should be about as accurate, and their ranges as honest, as the backtest says.

The backtest predicts every week from 2016 on using only data from before that week. But it was built with hindsight about which features and methods to keep. The live test has no hindsight: each estimate is logged before EIA publishes.

## Frozen for the test

- **Code and settings:** as at tag `live-test-v1`.
- **Backtest-derived files:** `outputs/backtest_combined.csv`, `outputs/range_backtest.csv`, `outputs/backtest_predictions.csv` and `outputs/backtest_predictions_nogrid.csv`. The live range calibration reads these, so they are not re-run during the test.
- **What continues as designed:** the daily data refresh, and the live models refitting on all published weeks at each run (`scripts/daily.py`, 17:00 UK daily).
- **Bug fixes:** any fix made during the test is dated and described here, and results are reported both up to the fix and overall.

## Scoring rules

- **Weeks:** every storage week from the week ending **20 November 2026** onwards.
- **The estimate:** the last row for that week in `outputs/nowcast_log.csv` whose `run_time` is before 14:00 UTC on EIA's release day for that week. It's the production estimate (`combined`) and its range (`p10`, `p25`, `p75`, `p90`).
- **The actual:** the implied weekly change from EIA's weekly Lower 48 storage series, measured the same way as in the backtest.
- **Missing weeks:** if no estimate was logged before the release (for example, the PC was off), the week counts as missing. It is not filled in afterwards. The number of missing weeks is reported.
- **Main readout:** after **16 weeks**, the weeks ending 20 November 2026 to 5 March 2027, which is the 2026–27 withdrawal season. Interim readouts are allowed but are labelled interim.

## Expected results

The test period is winter, when errors are larger, so the expectations come from the backtest's winter weeks (November to March, 2016–2026).

| Measure | Expected | Range consistent with the backtest, 16 weeks* | Clearly worse than the backtest if |
|---|---|---|---|
| Mean absolute error of the estimate | **≈ 12.3 Bcf** (backtest winter; 11.5 in 2023+ winters) | about 7.5 to 18.4 Bcf | above ~18.4 Bcf |
| Share of actuals inside the 80% range | **≈ 80%** (backtest winter 78%) | 9 to 16 of 16 weeks | fewer than 9 of 16 inside |
| Share of actuals inside the 50% range | **≈ 50%** | 4 to 12 of 16 weeks | fewer than 4, or more than 12 |
| Beats the 5-year average | **Yes, by a wide margin** (backtest winter: 12.3 vs 49.9 Bcf) | – | not significantly better (Diebold–Mariano p > 0.05) |

\*From resampling backtest winter errors (MAE) and the binomial distribution (coverage) for 16 weeks. Sixteen weeks is a short sample, so these bands are wide. The test can catch a badly broken live system, but it can't distinguish an MAE of 11 from 13.

## Interpretation, fixed in advance

- **Within the expected ranges:** the backtest is confirmed as a fair guide to live performance.
- **MAE above ~18.4 Bcf, or 80% coverage below 9 of 16:** the live system is worse than the backtest claims. Likely causes to check, in order:
  1. data arriving later than the backtest assumed;
  2. EIA reclassifications or revisions;
  3. a real drop in accuracy.
  Each is reported with what was found.
- **Results are reported however they come out.**

## Changes made during the test

- **7 December 2026 (committed 19 December):** `scripts/daily.py` and its scheduled task now run without a console window. Closing that window had been stopping the daily run before it finished. This changes only how the run is launched: the data, model, settings and estimates are unaffected, and no scored week was missed.
- **25 December 2026:** the EIA began refusing the power grid download because of the request header the script sent, so the daily runs from 20 to 24 December failed and logged no estimates. The custom header was removed from `nowcast/data_grid.py`. The data source, model and settings are unchanged. No scored week was missed: the week ending 18 December is scored on the estimate logged on 18 December.
- **30 December 2026:** two fixes to the same download, made before the new year could trigger them. A new six-month grid file that the EIA has not published yet is now skipped instead of stopping the run, and a finished six-month file keeps updating for two weeks, so its last days are complete. The model and settings are unchanged, and no estimate had been affected.
