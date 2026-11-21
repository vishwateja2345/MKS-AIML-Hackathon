"""Round 3: how much of the series-level 19-month total error is noise and how much is excess (level) error?"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "level_error.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


pd.set_option("display.width", 220)
bt = pd.read_parquet(ROOT / "outputs" / "backtest" / "backtest_predictions.parquet")
col = "Final"
sp = pd.read_csv(ROOT / "outputs" / "anomalies" / "series_profile.csv")[["SKU_ID", "Region", "First_Month", "Cycle_Last_12m"]]
g = bt.groupby(["Origin", "SKU_ID", "Region"]).agg(A=("Actual", "sum"), F=(col, "sum"), n_on=("Actual", lambda x: int((x > 0).sum())),
                                                  m=("Actual", "size"), fam=("Product_Family", "first"), chan=("Sales_Channel", "first")).reset_index()
g = g.merge(sp, on=["SKU_ID", "Region"], how="left")
g["age_m"] = (pd.to_datetime(g.Origin + "-01").dt.year - pd.to_datetime(g.First_Month.astype(str) + "-01").dt.year) * 12 + (pd.to_datetime(g.Origin + "-01").dt.month - pd.to_datetime(g.First_Month.astype(str) + "-01").dt.month)
g = g[(g.n_on >= 6) & (g.A > 0) & (g.F > 0) & (g.m >= 10)].copy()
g["lr"] = np.log(g.A / g.F)
P(f"series x origin cells: {len(g):,}; mean log ratio {g.lr.mean():+.4f}; sd {g.lr.std():.4f}")
sigma = 0.30
g["noise_sd"] = sigma / np.sqrt(g.n_on)
P(f"mean expected noise sd (sigma 0.30/sqrt(n_on)): {g.noise_sd.mean():.4f}; rms {np.sqrt((g.noise_sd ** 2).mean()):.4f}")
for name, key in [("n_on bins", pd.cut(g.n_on, [5, 8, 12, 16, 19])), ("Origin", g.Origin), ("fam", g.fam), ("chan", g.chan),
                  ("Region", g.Region), ("age", pd.cut(g.age_m, [-1, 24, 36, 48, 60, 100])), ("cycle", g.Cycle_Last_12m)]:
    rows = []
    for k, h in g.groupby(key, observed=True):
        tot = h.lr.var(ddof=1)
        noise = (h.noise_sd ** 2).mean()
        rows.append({"key": str(k), "n": len(h), "mean": h.lr.mean(), "sd": np.sqrt(tot), "noise_sd": np.sqrt(noise),
                     "excess_sd": np.sqrt(max(tot - noise, 0)), "excess_share_of_var": max(tot - noise, 0) / tot})
    P(f"\n== {name}")
    P(pd.DataFrame(rows).round(3).to_string(index=False))
# series-level persistence: does the log ratio of the same series persist between consecutive origins?
w = g.pivot_table(index=["SKU_ID", "Region"], columns="Origin", values="lr")
P("\ncorrelation of series log ratios between origins (persistence of series-level error):")
P(w.corr().round(3).to_string())
OUT.close()
