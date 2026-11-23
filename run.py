"""Weekly US natural gas storage nowcast from weather.

    python run.py data        # download/update EIA + weather, build feature table
    python run.py weights     # show hand / prior / fitted city weights side by side
    python run.py backtest    # walk-forward backtest (all weighting modes), charts, SHAP
    python run.py nowcast     # predict the unreported week(s)
    python run.py all         # data, backtest, nowcast
Add --refresh to re-download everything from scratch.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from nowcast import config, data_eia, data_grid, data_weather, features, models, weights

TABLE = config.DATA_PROC / "weekly_table.parquet"
WEIGHT_MODES = ["hand", "prior", "fitted"]


def cmd_data(refresh: bool):
    storage = data_eia.load_storage(refresh)
    hh = data_eia.load_henry_hub_weekly(refresh)
    print(f"EIA storage: {storage.index.min().date()} -> {storage.index.max().date()} ({len(storage)} weeks)")
    wx = features.weekly_weather(data_weather.load_all(refresh))
    grid = data_grid.load_weekly(refresh)
    table = features.build_table(storage, hh, wx, grid)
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

    # Chart: last 3 years of actual vs best model and the naive benchmark.
    recent = bt[bt.index >= bt.index.max() - pd.DateOffset(years=3)]
    fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True, height_ratios=[3, 1])
    ax[0].plot(recent.index, recent["actual"], color="black", lw=1.8, label="EIA actual")
    for kind, color in (("xgb_on_ridge", "#2a6fdb"), ("seasonal_naive", "#b0b0b0")):
        ax[0].plot(recent.index, recent[kind], color=color, lw=1.2, label=kind)
    ax[0].axhline(0, color="grey", lw=0.5)
    ax[0].set_ylabel("Weekly storage change (Bcf)")
    ax[0].legend(frameon=False)
    ax[0].set_title(f"Out-of-sample weekly storage change nowcast ({config.WEIGHT_MODE} weights)")
    ax[1].bar(recent.index, recent["xgb_on_ridge"] - recent["actual"], width=5, color="#2a6fdb")
    ax[1].set_ylabel("Error (Bcf)")
    fig.tight_layout()
    fig.savefig(config.OUTPUTS / "backtest_recent.png", dpi=130)

    _shap_summary(_weighted(df)[0])
    print(f"\nSaved predictions, scores and charts to {config.OUTPUTS}")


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


def cmd_nowcast():
    df, _ = _weighted(_load_table())
    lab = df[df["target"].notna()]
    # Only full Sat-Fri weeks: a partial week's degree-day sums aren't comparable.
    todo = df[df["target"].isna() & (df["wx_days"] == 7)].copy()
    if todo.empty:
        print("Nothing to nowcast: every complete week with weather data is already reported.")
        return
    fitted = {k: models.Model(k).fit(lab) for k in models.MODEL_KINDS}
    rows = []
    prev = None  # (feature row, predicted change) for the previous unreported week
    for wk in todo.index:
        x = todo.loc[[wk]].copy()
        # A week beyond the next EIA report needs last week's storage figures,
        # which aren't out yet: roll them forward using our own nowcast.
        if prev is not None and pd.isna(x["chg_lag1"].iloc[0]):
            px, pchg = prev
            x["chg_lag2"] = px["chg_lag1"].iloc[0]
            x["chg_lag1"] = pchg
            x["chg_lag1_vs_norm"] = pchg - px["chg_seasonal_norm"].iloc[0]
            x["storage_lag1"] = px["storage_lag1"].iloc[0] + pchg
            x["storage_vs_5yr_lag1"] = (px["storage_vs_5yr_lag1"].iloc[0]
                                        + pchg - px["chg_seasonal_norm"].iloc[0])
        preds = {k: float(m.predict(x)[0]) for k, m in fitted.items()}
        prev = (x, preds["xgb_on_ridge"])
        rows.append({"week_ending": wk.date(), "weather_days": int(x["wx_days"].iloc[0]),
                     "forecast_days": int(x["wx_fcst_days"].iloc[0]), **preds})
    out = pd.DataFrame(rows).set_index("week_ending").round(1)
    out.to_csv(config.OUTPUTS / "nowcast_latest.csv")
    last = lab.index.max()
    print(f"Weights: {config.WEIGHT_MODE}")
    print(f"Last EIA-reported week: {last.date()}  change {lab.loc[last, 'target']:+.0f} Bcf, "
          f"storage {lab.loc[last, 'storage_lag1'] + lab.loc[last, 'target']:.0f} Bcf")
    print("\nPredicted weekly storage change (Bcf; negative = withdrawal):")
    print(out.to_string())
    print("\nforecast_days > 0 means part of that week's weather is a forecast, not an observation.")


def cmd_markets():
    from nowcast import markets
    path = config.OUTPUTS / "backtest_predictions.csv"
    if not path.exists():
        raise SystemExit("Run `python run.py backtest` first.")
    bt = pd.read_csv(path, index_col=0, parse_dates=True)
    res, ev = markets.event_study(bt, _load_table(), markets.load_prices())
    res.to_csv(config.OUTPUTS / "market_reaction.csv")
    ev.to_csv(config.OUTPUTS / "market_events.csv")
    print(f"Report-day reaction to the storage surprise (actual - our nowcast), "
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
    ap.add_argument("cmd", choices=["data", "weights", "backtest", "nowcast", "markets", "all"])
    ap.add_argument("--refresh", action="store_true")
    a = ap.parse_args()
    if a.cmd in ("data", "all"):
        cmd_data(a.refresh)
    if a.cmd == "weights":
        cmd_weights()
    if a.cmd in ("backtest", "all"):
        cmd_backtest()
    if a.cmd in ("nowcast", "all"):
        cmd_nowcast()
    if a.cmd in ("markets", "all"):
        cmd_markets()
