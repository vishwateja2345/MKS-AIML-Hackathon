"""Round 3, experiment 7: does smoothing a series' forecast across adjacent horizons (relative to its group's shape) help?"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "exp7.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


bt = pd.read_parquet(ROOT / "outputs" / "backtest" / "backtest_predictions.parquet")
sp = pd.read_csv(ROOT / "outputs" / "anomalies" / "series_profile.csv")[["SKU_ID", "Region", "Cycle_Last_12m"]]
bt = bt.merge(sp, on=["SKU_ID", "Region"], how="left")
bt["grp"] = bt.Product_Family + "|" + bt.Region
mon = bt[bt.Cycle_Last_12m == "monthly"].copy()
P(f"monthly-cycle rows {len(mon):,} of {len(bt):,} ({mon.Actual.sum() / bt.Actual.sum():.3f} of actual units)")
gm = mon.groupby(["Origin", "grp", "h"]).Final.mean().rename("gm").reset_index()
mon = mon.merge(gm, on=["Origin", "grp", "h"])
mon["q"] = np.where(mon.gm > 0, mon.Final / mon.gm, np.nan)
rows = []
piv = mon.pivot_table(index=["Origin", "SKU_ID", "Region"], columns="h", values="q")
lq = np.log(piv.where(piv > 0))
d2 = lq.iloc[:, 1:-1].values - 0.5 * (lq.iloc[:, :-2].values + lq.iloc[:, 2:].values)
P(f"roughness (sd of 2nd difference of log q across h): {np.nanstd(d2):.4f}; MAD {np.nanmedian(np.abs(d2)):.4f}")


def wape(a, f):
    return float(np.abs(a - f).sum() / a.sum())


def smooth(kernel):
    k = np.array(kernel, float)
    k = k / k.sum()
    q = piv.values
    out = q.copy()
    h = len(k) // 2
    for j in range(h, q.shape[1] - h):
        seg = q[:, j - h:j + h + 1]
        ok = np.isfinite(seg).all(1)
        out[ok, j] = seg[ok] @ k
    sm = pd.DataFrame(out, index=piv.index, columns=piv.columns).stack().rename("qs").reset_index()
    m = mon.merge(sm, on=["Origin", "SKU_ID", "Region", "h"], how="left")
    pred = np.where(m.qs.notna(), m.qs * m.gm, m.Final)
    return wape(m.Actual, pred), wape(m.Actual, m.Final)


for name, k in [("3-pt [1,2,1]", [1, 2, 1]), ("3-pt [1,1,1]", [1, 1, 1]), ("5-pt [1,2,3,2,1]", [1, 2, 3, 2, 1]), ("5-pt flat", [1, 1, 1, 1, 1]), ("7-pt flat", [1] * 7)]:
    w_s, w_0 = smooth(k)
    P(f"{name:20s} monthly-series WAPE {w_s:.4f} vs {w_0:.4f} (delta {100 * (w_s - w_0):+.3f} pts)")
OUT.close()
