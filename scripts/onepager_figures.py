"""One-pager charts: backtest estimate with its calibrated range, last 3 years and
last 6 months. Redrawn from the saved range backtest (outputs/), nothing is re-run."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nowcast import config, uncertainty as unc  # noqa: E402

res = pd.read_csv(unc.RANGE_BT, index_col=0, parse_dates=True)
ev = res.dropna(subset=[f"{m}_cal_q10" for m in ("seasonal", "linear_q", "xgb_q")])
m = f"{unc.DEFAULT_METHOD}_cal"


def draw(offset, title, fname, fmt, locator):
    r = ev[ev.index >= ev.index.max() - offset]
    lo80, hi80 = r["blend"] + r[f"{m}_q10"], r["blend"] + r[f"{m}_q90"]
    lo50, hi50 = r["blend"] + r[f"{m}_q25"], r["blend"] + r[f"{m}_q75"]
    actual = r["blend"] + r["error"]
    outside = (actual < lo80) | (actual > hi80)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.fill_between(r.index, lo80, hi80, color="#2a6fdb", alpha=0.18, lw=0, label="80% range")
    ax.fill_between(r.index, lo50, hi50, color="#2a6fdb", alpha=0.30, lw=0, label="50% range")
    ax.plot(r.index, r["blend"], color="#2a6fdb", lw=1.4, label="Estimate (backtest)")
    ax.plot(r.index, actual, color="black", lw=1.1, label="EIA actual")
    ax.scatter(r.index[outside], actual[outside], color="#d1495b", s=16, zorder=4,
               label=f"Outside 80% range ({outside.mean():.0%} of weeks)")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_ylabel("Weekly storage change (Bcf)")
    ax.set_title(title)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.08))
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
    fig.tight_layout()
    fig.savefig(config.OUTPUTS / fname, dpi=160)


draw(pd.DateOffset(years=3), "Last 3 years", "onepager_range_3y.png", "%b %Y", mdates.MonthLocator(bymonth=[1, 7]))
draw(pd.DateOffset(months=6), "Last 6 months", "onepager_range_6m.png", "%b %Y", mdates.MonthLocator(interval=2))
