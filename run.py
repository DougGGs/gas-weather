"""Weekly US natural gas storage nowcast from weather.

    python run.py data        # download/update EIA + weather, build feature table
    python run.py weights     # show hand / prior / fitted city weights side by side
    python run.py backtest    # walk-forward backtest (all weighting modes), charts, SHAP
    python run.py regional    # regional models + national/regional blend (production estimate)
    python run.py nowcast     # predict the unreported week(s); logged to outputs/nowcast_log.csv
    python run.py ensemble    # range for upcoming weeks from GFS + ECMWF ensemble members
    python run.py check       # compare logged nowcasts with EIA actuals once published
    python run.py markets     # report-day market reaction to the storage surprise
    python run.py all         # data, backtest, regional, nowcast, markets
Add --refresh to re-download everything from scratch.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nowcast import (config, data_eia, data_grid, data_lng, data_supply, data_weather, features,
                     live, models, weights)

TABLE = config.DATA_PROC / "weekly_table.parquet"
WEIGHT_MODES = ["hand", "prior", "fitted"]


def cmd_data(refresh: bool):
    storage = data_eia.load_storage(refresh)
    hh = data_eia.load_henry_hub_weekly(refresh)
    print(f"EIA storage: {storage.index.min().date()} -> {storage.index.max().date()} ({len(storage)} weeks)")
    wx = features.weekly_weather(data_weather.load_all(refresh))
    grid = data_grid.load_weekly(refresh)
    nuclear = data_supply.nuclear_weekly(refresh)
    rigs = data_supply.gas_rigs_weekly(refresh)
    lng = data_lng.lng_weekly(refresh)
    table = features.build_table(storage, hh, wx, grid, nuclear, rigs, lng)
    table.to_parquet(TABLE)
    print(f"Feature table: {table.shape[0]} weeks x {len(features.feature_columns(table))} features -> {TABLE}")


def _load_table() -> pd.DataFrame:
    if not TABLE.exists():
        raise SystemExit("No feature table yet: run `python run.py data` first.")
    return pd.read_parquet(TABLE)


def _weighted(df: pd.DataFrame, mode: str = config.WEIGHT_MODE):
    """Re-weight the whole table using weights fitted on every reported week."""
    lab = df[df["target"].notna()]
    w = weights.get_weights(mode, train=lab)
    return features.apply_weights(df, *w), w


def cmd_weights():
    df = _load_table()
    lab = df[df["target"].notna()]
    prior = weights.prior_weights()
    hand_h, _ = weights.hand_weights()
    fit_h, fit_c = weights.fit_weights(lab, prior)
    t = pd.DataFrame({
        "hand": hand_h, "heat_prior": prior[0], "heat_fitted": fit_h,
        "cool_prior": prior[1], "cool_fitted": fit_c,
    })
    t.insert(0, "region", [config.CITIES[n][2] for n in t.index])
    t = (t.set_index("region", append=True).mul(100).round(1)
         .sort_values("heat_fitted", ascending=False))
    t.to_csv(config.OUTPUTS / "city_weights.csv")
    print("City weights, % of national total (fitted on all reported weeks, "
          f"shrinkage lambda = {fit_h.attrs['lambda']:.3g}):")
    print(t.to_string())


def _recent_chart(bt: pd.DataFrame, lines: list[tuple[str, str, str]], title: str, filename: str,
                  show_naive: bool = True):
    """Last 3 years: actual vs predictions (first line's errors in the lower panel)."""
    recent = bt[bt.index >= bt.index.max() - pd.DateOffset(years=3)]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[3, 1])
    ax[0].plot(recent.index, recent["actual"], color="black", lw=1.8, label="EIA actual")
    naive = [("seasonal_naive", "5-year average", "#b0b0b0")] if show_naive else []
    for i, (col, label, color) in enumerate([*lines, *naive]):
        if col in recent:  # first line is the headline: draw it on top
            ax[0].plot(recent.index, recent[col], color=color, lw=1.4 if i == 0 else 1.0,
                       label=label, zorder=3 if i == 0 else 2)
    ax[0].axhline(0, color="grey", lw=0.5)
    ax[0].set_ylabel("Weekly storage change (Bcf)")
    ax[0].legend(frameon=False)
    ax[0].set_title(f"Out-of-sample weekly storage change: {title}")
    main, label, color = lines[0]
    err = recent[main] - recent["actual"]
    ax[1].bar(recent.index, err, width=5, color=color)
    ax[1].set_ylabel("Error (Bcf)")
    ax[1].set_title(f"{label} error, last 3 years (average miss {err.abs().mean():.1f} Bcf)", fontsize=9)
    fig.tight_layout()
    fig.savefig(config.OUTPUTS / filename, dpi=130)
    plt.close(fig)


def cmd_backtest():
    df = _load_table()
    print(f"Walk-forward backtest from {config.BACKTEST_START}, refit every {config.REFIT_EVERY_WEEKS} weeks:")
    results = {}
    for mode in WEIGHT_MODES:
        print(f"  weights = {mode} ...")
        results[mode] = models.walk_forward(df, weight_mode=mode)
    scores = []
    for mode, bt in results.items():
        s = models.score(bt)
        if mode != "hand":  # seasonal naive doesn't use weather: show once
            s = s.drop(index="seasonal_naive")
        scores.append(s.assign(weights=mode))
    sc = pd.concat(scores).reset_index().set_index(["model", "weights"]).sort_values("MAE")
    sc.to_csv(config.OUTPUTS / "backtest_scores.csv")
    bt = results[config.WEIGHT_MODE]
    bt.to_csv(config.OUTPUTS / "backtest_predictions.csv")
    print("\nError in Bcf (lower is better):")
    print(sc.to_string())

    _recent_chart(bt, [("xgb_on_ridge", "national model", "#2a6fdb")],
                  f"national model only ({config.WEIGHT_MODE} weights)", "backtest_recent_national.png")

    _feature_ablation(df, bt)
    _shap_summary(_weighted(df)[0])
    print(f"\nSaved predictions, scores and charts to {config.OUTPUTS}")


ABLATION_GROUPS = ["grid", "lng", "rigs", "nuclear", "gridreg"]


def _feature_ablation(df: pd.DataFrame, base_bt: pd.DataFrame):
    """Does each feature group earn its place? Groups in the model are re-run
    without it; groups dropped in config are re-run with it added back. Tested
    week by week (Diebold-Mariano)."""
    print(f"\nFeature groups (xgb_on_ridge, {config.WEIGHT_MODE} weights): "
          "effect = MAE without the group - MAE with it (positive = group helps)")
    base_err = base_bt["xgb_on_ridge"] - base_bt["actual"]
    default = tuple(config.EXCLUDED_FEATURE_GROUPS)
    summer = ~base_bt.index.month.isin([11, 12, 1, 2, 3])
    rows = []
    for group in ABLATION_GROUPS:
        in_model = group not in default
        exclude = (*default, group) if in_model else tuple(g for g in default if g != group)
        bt = models.walk_forward(df, kinds=["xgb_on_ridge"], weight_mode=config.WEIGHT_MODE,
                                 exclude=exclude)
        if group == "grid":  # residuals for forward weeks that lack grid data
            bt.to_csv(config.OUTPUTS / "backtest_predictions_nogrid.csv")
        err = bt["xgb_on_ridge"] - bt["actual"]
        e_without, e_with = (err, base_err) if in_model else (base_err, err)
        res = models.dm_test(e_without, e_with)
        rows.append({"group": group, "status": "in model" if in_model else "dropped",
                     "MAE without": e_without.abs().mean(), "MAE with": e_with.abs().mean(),
                     "effect": res["mae_gain"], "p": res["p"],
                     "effect summer": e_without[summer].abs().mean() - e_with[summer].abs().mean(),
                     "effect winter": e_without[~summer].abs().mean() - e_with[~summer].abs().mean()})
    t = pd.DataFrame(rows).set_index("group").round(3)
    t.to_csv(config.OUTPUTS / "feature_ablation.csv")
    print(t.to_string())


def _shap_summary(df: pd.DataFrame):
    import shap
    lab = df[df["target"].notna()]
    m = models.Model("xgb").fit(lab)
    sv = shap.TreeExplainer(m.xgb).shap_values(lab[m.cols])
    plt.figure()
    shap.summary_plot(sv, lab[m.cols], max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(config.OUTPUTS / "shap_summary.png", dpi=130)
    plt.close("all")


NOWCAST_LOG = config.OUTPUTS / "nowcast_log.csv"
COMBINED_BT = config.OUTPUTS / "backtest_combined.csv"


def _blend(table: pd.DataFrame, kinds=("xgb_on_ridge",)):
    from nowcast import regional
    w = weights.get_weights(config.WEIGHT_MODE, train=table[table["target"].notna()])
    return regional.Blend(table, *w, data_eia.load_regional_storage(), kinds=kinds)


def cmd_nowcast():
    table = _load_table()
    # Only full Sat-Fri weeks: a partial week's degree-day sums aren't comparable.
    weeks = table.index[table["target"].isna() & (table["wx_days"] == 7)]
    if weeks.empty:
        print("Nothing to nowcast: every complete week with weather data is already reported.")
        return
    blend = _blend(table, kinds=models.MODEL_KINDS)
    preds = blend.predict(table, weeks)
    preds.insert(0, "weather_days", table.loc[weeks, "wx_days"].astype(int))
    preds.insert(1, "forecast_days", table.loc[weeks, "wx_fcst_days"].astype(int))
    out = preds.round(1)
    out.index = out.index.date
    out.index.name = "week_ending"
    out.to_csv(config.OUTPUTS / "nowcast_latest.csv")

    stamp = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
    log = out.reset_index().assign(run_time=stamp)
    if NOWCAST_LOG.exists():
        log = pd.concat([pd.read_csv(NOWCAST_LOG), log.astype({"week_ending": str})], ignore_index=True)
    log.to_csv(NOWCAST_LOG, index=False)

    lab = table[table["target"].notna()]
    last = lab.index.max()
    print(f"Weights: {config.WEIGHT_MODE}")
    print(f"Last EIA-reported week: {last.date()}  change {lab.loc[last, 'target']:+.0f} Bcf, "
          f"storage {lab.loc[last, 'storage_lag1'] + lab.loc[last, 'target']:.0f} Bcf")
    show = ["weather_days", "forecast_days", "grid_model", "seasonal_naive", "national",
            "regions_sum", "combined"]
    print("\nPredicted weekly storage change (Bcf; negative = withdrawal). "
          "'combined' = production estimate (average of national and sum of regions):")
    print(out[show].to_string())
    print("\nBy region:")
    print(out.filter(like="region_").rename(columns=lambda c: c.removeprefix("region_")).to_string())
    print("\nforecast_days > 0: part of that week's weather is a forecast. grid_model False: the week's "
          "grid data isn't complete, so models trained without grid features are used.")
    print(f"Logged to {NOWCAST_LOG} (use `run.py check` after EIA publishes).")


def cmd_check():
    """Score every logged nowcast whose week EIA has since published."""
    if not NOWCAST_LOG.exists():
        raise SystemExit("No nowcast log yet: run `python run.py nowcast` first.")
    log = pd.read_csv(NOWCAST_LOG, parse_dates=["week_ending"])
    actual = data_eia.load_storage(refresh=True).diff().rename("actual")
    log = log.join(actual, on="week_ending")
    done = log[log["actual"].notna()].copy()
    if done.empty:
        print(f"None of the logged weeks is published yet (latest EIA week: {actual.index.max().date()}).")
        return
    # Older log rows predate the blend: fall back to the national model there.
    pred = done["combined"] if "combined" in done else pd.Series(float("nan"), index=done.index)
    done["prediction"] = pred.fillna(done["xgb_on_ridge"] if "xgb_on_ridge" in done else done["national"])
    done["error"] = done["prediction"] - done["actual"]
    cols = ["run_time", "week_ending", "forecast_days", "prediction", "seasonal_naive", "actual", "error"]
    print("Logged nowcasts vs EIA actuals (Bcf; error = prediction - actual):")
    print(done[cols].round(1).to_string(index=False))
    print(f"\nMean absolute error over {len(done)} logged predictions: {done['error'].abs().mean():.1f} Bcf "
          "(backtest average ~11.5)")


def cmd_ensemble():
    from nowcast import ensemble
    if not COMBINED_BT.exists():
        raise SystemExit("Run `python run.py backtest` and `python run.py regional` first "
                         "(the model-error range comes from them).")
    nogrid = config.OUTPUTS / "backtest_predictions_nogrid.csv"
    table = _load_table()
    print("Fitting national + regional models ...")
    blend = _blend(table)
    print("Ensemble weather forecasts:")
    out = ensemble.run(table, blend, COMBINED_BT, "combined", nogrid if nogrid.exists() else None)
    show = out[out["ensemble"] == "all"].set_index("week_ending").drop(columns=["run_time", "ensemble"])
    print("\nPredicted storage change per week, all members pooled (Bcf; negative = withdrawal):")
    print("  weather_p10..p90: range from weather uncertainty alone")
    print("  total_p10..p90:   adding the model's own typical errors for that time of year\n")
    print(show.to_string())
    by_ens = out[out["ensemble"] != "all"].pivot(index="week_ending", columns="ensemble", values="mean")
    print("\nMean by ensemble (a gap between the two is itself a sign of uncertainty):")
    print(by_ens.to_string())
    rev = ensemble.revisions()
    if not rev.empty:
        print("\nRevision since the previous logged run:")
        print(rev.to_string())
    print(f"\nLogged to {ensemble.LOG}")


def cmd_regional():
    from nowcast import regional
    bt_path = config.OUTPUTS / "backtest_predictions.csv"
    if not bt_path.exists():
        raise SystemExit("Run `python run.py backtest` first (the national model to compare with).")
    df = _load_table()
    print("Regional models (EIA-based prior weights, walk-forward):")
    national_bt = pd.read_csv(bt_path, index_col=0, parse_dates=True)
    table, tests, weekly = regional.backtest(df, data_eia.load_regional_storage(), national_bt)
    table.to_csv(config.OUTPUTS / "regional_scores.csv")
    weekly.to_csv(COMBINED_BT)
    print("\nMAE in Bcf (regions: model vs that region's 5-year-average benchmark):")
    print(table.to_string())
    print("\nAgainst the national model alone (mae_gain > 0 = better than national):")
    print(tests.to_string())
    weekly["seasonal_naive"] = national_bt["seasonal_naive"]
    _recent_chart(weekly, [("combined", "production blend", "#2a6fdb"),
                           ("national", "national model alone", "#e08a2c")],
                  "production blend (national + regional)", "backtest_recent.png")
    _recent_chart(weekly, [("combined", "production blend", "#2a6fdb")],
                  "EIA actual vs production blend", "backtest_recent_blend_only.png", show_naive=False)
    print(f"\nWeekly predictions saved to {COMBINED_BT}; chart: backtest_recent.png")


def cmd_markets():
    from nowcast import markets
    path = COMBINED_BT if COMBINED_BT.exists() else config.OUTPUTS / "backtest_predictions.csv"
    col = "combined" if path == COMBINED_BT else "xgb_on_ridge"
    if not path.exists():
        raise SystemExit("Run `python run.py backtest` (and `regional`) first.")
    bt = pd.read_csv(path, index_col=0, parse_dates=True)
    res, ev = markets.event_study(bt, _load_table(), markets.load_prices(), model=col)
    res.to_csv(config.OUTPUTS / "market_reaction.csv")
    ev.to_csv(config.OUTPUTS / "market_events.csv")
    print(f"Report-day reaction to the storage surprise (actual - our {col} nowcast), "
          f"{ev.index.min().date()} -> {ev.index.max().date()}")
    print("pct_per_10bcf: % move per 10 Bcf more gas than expected (stocks are relative to SPY)")
    print("t: |t| > 2 is roughly significant.  naive_*: same test with actual - 5yr avg.")
    print("placebo_t: same surprise vs the day BEFORE the report; should be ~0.\n")
    print(res.to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(ev["surprise_model"], ev["ret_UNG"], s=10, alpha=0.5, color="#2a6fdb")
    ax.axhline(0, color="grey", lw=0.5); ax.axvline(0, color="grey", lw=0.5)
    ax.set_xlabel("Storage surprise: actual - nowcast (Bcf)")
    ax.set_ylabel("UNG return on report day (%)")
    ax.set_title("Gas price reaction to the storage surprise")
    fig.tight_layout()
    fig.savefig(config.OUTPUTS / "market_ung_scatter.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "weights", "backtest", "regional", "nowcast", "ensemble",
                                    "check", "markets", "all"])
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    if a.cmd in ("data", "all"):
        cmd_data(a.refresh)
    if a.cmd == "weights":
        cmd_weights()
    if a.cmd in ("backtest", "all"):
        cmd_backtest()
    if a.cmd in ("regional", "all"):
        cmd_regional()
    if a.cmd in ("nowcast", "all"):
        cmd_nowcast()
    if a.cmd in ("markets", "all"):
        cmd_markets()
    if a.cmd == "ensemble":
        cmd_ensemble()
    if a.cmd == "check":
        cmd_check()
