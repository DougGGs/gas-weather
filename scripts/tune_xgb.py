"""Honest XGBoost settings test: tune on 2016-2018, test the winner on 2019+.

    .venv\\Scripts\\python.exe scripts\\tune_xgb.py [--trials 40]

1. Tuning: random combinations of XGBoost settings (plus the current ones), each
   scored by walk-forward MAE of the national model over 2016-2018 only.
2. Lock the best combination.
3. Test, 2019 onwards (never seen during tuning): current vs tuned settings for
   the national model, the no-grid national model (used for weeks still in
   progress), the five regional models and the production blend, with the
   usual week-by-week significance test.
Nothing in config.py is changed: switching is a separate decision.

Outputs: outputs/xgb_tuning_trials.csv, outputs/xgb_tuning_test.csv,
outputs/xgb_tuning_summary.txt (progress log: outputs/xgb_tuning.log).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from nowcast import config, data_eia, features, models, regional, weights  # noqa: E402

TUNE_START, TUNE_END, TEST_START = "2016-01-01", "2018-12-31", "2019-01-01"
OUT = config.OUTPUTS
LOG = OUT / "xgb_tuning.log"


def say(msg: str):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def random_params(rng: np.random.Generator) -> dict:
    lr = float(np.exp(rng.uniform(np.log(0.01), np.log(0.1))))
    total = rng.uniform(6, 36)            # learning_rate x n_estimators (now 0.03 x 600 = 18)
    return dict(config.XGB_PARAMS,
                max_depth=int(rng.choice([2, 3, 4, 5, 6])),
                learning_rate=round(lr, 4),
                n_estimators=int(min(3000, max(100, round(total / lr)))),
                min_child_weight=int(rng.choice([1, 2, 3, 5, 8, 12, 20])),
                subsample=round(float(rng.uniform(0.5, 1.0)), 2),
                colsample_bytree=round(float(rng.uniform(0.3, 1.0)), 2),
                reg_lambda=round(float(np.exp(rng.uniform(np.log(0.1), np.log(20)))), 3))


TUNED_KEYS = ["max_depth", "learning_rate", "n_estimators", "min_child_weight",
              "subsample", "colsample_bytree", "reg_lambda"]


def tuning_blocks(df: pd.DataFrame) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Walk-forward blocks over the tuning years, with city weights fitted on the
    weeks before each block (same as the backtest), computed once for all trials."""
    lab = df[df["target"].notna()]
    test_idx = lab.index[(lab.index >= TUNE_START) & (lab.index <= TUNE_END)]
    prior = weights.prior_weights()
    blocks = []
    for i in range(0, len(test_idx), config.REFIT_EVERY_WEEKS):
        block = test_idx[i:i + config.REFIT_EVERY_WEEKS]
        w = weights.fit_weights(lab[lab.index < block[0]], prior)
        data = features.apply_weights(df, *w).loc[lab.index]
        blocks.append((data[data.index < block[0]], data.loc[block]))
    return blocks


def tune(df: pd.DataFrame, n_trials: int) -> pd.DataFrame:
    say("Preparing tuning blocks (city weights per block) ...")
    blocks = tuning_blocks(df)
    say(f"{len(blocks)} blocks, {sum(len(b[1]) for b in blocks)} weeks ({TUNE_START} to {TUNE_END})")
    rng = np.random.default_rng(0)
    trials = [dict(config.XGB_PARAMS)] + [random_params(rng) for _ in range(n_trials)]
    rows = []
    for t, p in enumerate(trials):
        t0 = time.time()
        err = []
        for train, test in blocks:
            m = models.Model("xgb_on_ridge", xgb_params=p).fit(train)
            err.append(m.predict(test) - test["target"].to_numpy())
        err = np.concatenate(err)
        rows.append({"trial": t, "label": "current" if t == 0 else "random",
                     **{k: p[k] for k in TUNED_KEYS}, "MAE_2016_2018": np.abs(err).mean()})
        say(f"trial {t:2d}/{len(trials) - 1}  MAE {np.abs(err).mean():6.3f}  "
            f"({time.time() - t0:4.0f}s)  {', '.join(f'{k}={p[k]}' for k in TUNED_KEYS)}")
        pd.DataFrame(rows).to_csv(OUT / "xgb_tuning_trials.csv", index=False)
    return pd.DataFrame(rows)


def with_params(p: dict, fn, *a, **k):
    """Run fn with config.XGB_PARAMS temporarily set to p (Model reads it at fit time)."""
    old = config.XGB_PARAMS
    config.XGB_PARAMS = p
    try:
        return fn(*a, **k)
    finally:
        config.XGB_PARAMS = old


def test(df: pd.DataFrame, current: dict, tuned: dict) -> tuple[pd.DataFrame, dict]:
    nogrid = ("grid", *config.EXCLUDED_FEATURE_GROUPS)
    res, err = [], {}
    for name, p in (("current", current), ("tuned", tuned)):
        say(f"Test {name}: national model ...")
        nat = with_params(p, models.walk_forward, df, kinds=["xgb_on_ridge"],
                          weight_mode=config.WEIGHT_MODE, start=TEST_START)
        say(f"Test {name}: no-grid national model ...")
        ng = with_params(p, models.walk_forward, df, kinds=["xgb_on_ridge"],
                         weight_mode=config.WEIGHT_MODE, start=TEST_START, exclude=nogrid)
        say(f"Test {name}: regional models ...")
        reg = data_eia.load_regional_storage()
        prior = weights.prior_weights()
        regs = {}
        for r in reg.columns:
            rt = regional.regional_table(df, reg[r], r, prior)
            regs[r] = with_params(p, models.walk_forward, rt, kinds=["xgb_on_ridge"],
                                  weight_mode="none", start=TEST_START)
        idx = nat.index
        for r in regs:
            idx = idx.intersection(regs[r].dropna().index)
        actual = nat.loc[idx, "actual"]
        reg_sum = sum(regs[r].loc[idx, "xgb_on_ridge"] for r in regs)
        blend = regional.NATIONAL_SHARE * nat.loc[idx, "xgb_on_ridge"] + (1 - regional.NATIONAL_SHARE) * reg_sum
        err[name] = {"national": nat.loc[idx, "xgb_on_ridge"] - actual,
                     "national_nogrid": ng.loc[idx, "xgb_on_ridge"] - actual,
                     "regions_sum": reg_sum - actual, "blend": blend - actual,
                     **{f"region_{r}": regs[r].loc[idx, "xgb_on_ridge"] - regs[r].loc[idx, "actual"]
                        for r in regs}}
    for est in err["current"]:
        a, b = err["current"][est], err["tuned"][est]
        t = models.dm_test(a, b)
        res.append({"estimate": est, "weeks": len(a), "MAE_current": a.abs().mean(),
                    "MAE_tuned": b.abs().mean(), "gain": t["mae_gain"], "p": t["p"]})
    return pd.DataFrame(res).set_index("estimate"), err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=40)
    a = ap.parse_args()
    LOG.write_text("", encoding="utf-8")
    t0 = time.time()
    df = pd.read_parquet(config.DATA_PROC / "weekly_table.parquet")

    trials = tune(df, a.trials)
    best = trials.sort_values("MAE_2016_2018").iloc[0]
    cur = trials.iloc[0]
    tuned = dict(config.XGB_PARAMS, **{k: (int(best[k]) if k in ("max_depth", "n_estimators", "min_child_weight")
                                          else float(best[k])) for k in TUNED_KEYS})
    say(f"Best on 2016-2018: trial {int(best['trial'])}, MAE {best['MAE_2016_2018']:.3f} "
        f"(current settings {cur['MAE_2016_2018']:.3f}, rank "
        f"{int((trials['MAE_2016_2018'] < cur['MAE_2016_2018']).sum()) + 1} of {len(trials)})")

    if int(best["trial"]) == 0:
        table = None
        say("The current settings won the tuning stage: nothing to test.")
    else:
        table, _ = test(df, dict(config.XGB_PARAMS), tuned)
        table.round(3).to_csv(OUT / "xgb_tuning_test.csv")

    lines = ["XGBoost settings test",
             f"Tuning: {len(trials)} combinations (current + {a.trials} random), national model, "
             f"walk-forward MAE {TUNE_START[:4]}-{TUNE_END[:4]}.",
             "", "Top 5 on the tuning years:",
             trials.sort_values("MAE_2016_2018").head(5).round(4).to_string(index=False),
             "", f"Current settings: MAE {cur['MAE_2016_2018']:.3f}, rank "
             f"{int((trials['MAE_2016_2018'] < cur['MAE_2016_2018']).sum()) + 1} of {len(trials)}",
             "", "Chosen settings: " + ", ".join(f"{k}={tuned[k]}" for k in TUNED_KEYS),
             "Current settings: " + ", ".join(f"{k}={config.XGB_PARAMS[k]}" for k in TUNED_KEYS)]
    if table is not None:
        lines += ["", f"Test, {TEST_START[:4]} onwards (not used in tuning). gain > 0 = tuned is better; "
                  "p < 0.05 = significant:", table.round(3).to_string()]
    lines += ["", f"Total time: {(time.time() - t0) / 60:.0f} min"]
    (OUT / "xgb_tuning_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    say("Done. Summary: outputs/xgb_tuning_summary.txt")


if __name__ == "__main__":
    main()
