"""Round 3: same ACF analysis restricted to one powertrain class, groups = family x region within the class."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "acf2.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


dh = pd.read_parquet(ROOT / "outputs" / "clean" / "demand_history.parquet", columns=["Date", "SKU_ID", "Region", "Product_Family", "Demand_Model"])
sp = pd.read_csv(ROOT / "outputs" / "anomalies" / "series_profile.csv")
sm = pd.read_csv(ROOT / "outputs" / "clean" / "sku_master_clean.csv").set_index("SKU_ID")
months = sorted(dh.Date.unique())
mi = {m: i for i, m in enumerate(months)}
yrs = np.array([int(m[:4]) for m in months])
for app in ["Universal", "ICE", "EV"]:
    mon = sp[(sp.Cycle_Last_12m == "monthly") & (sp.Months_Observed >= 60) & (sp.Region != "Middle East & Africa")]
    mon = mon[mon.SKU_ID.map(sm.Powertrain_Application) == app][["SKU_ID", "Region"]]
    d = dh.merge(mon, on=["SKU_ID", "Region"])
    keys = d[["SKU_ID", "Region", "Product_Family"]].drop_duplicates().reset_index(drop=True)
    keys["s"] = np.arange(len(keys))
    d = d.merge(keys[["SKU_ID", "Region", "s"]], on=["SKU_ID", "Region"])
    S, T = len(keys), len(months)
    Y = np.full((S, T), np.nan)
    Y[d.s.values, d.Date.map(mi).values] = d.Demand_Model.values
    Y[Y <= 0] = np.nan
    L = np.log(Y)
    grp = keys.Product_Family.astype(str) + "|" + keys.Region.astype(str)
    R = L.copy()
    for g, rows in grp.groupby(grp).groups.items():
        rows = np.asarray(rows)
        R[rows] = L[rows] - np.nanmean(L[rows], axis=0, keepdims=True)
    R = R - np.nanmean(R, axis=1, keepdims=True)
    var = np.nanmean(R ** 2)
    acf = []
    for k in (1, 2, 3, 6, 9, 12, 15, 18, 24, 30, 36):
        a, b = R[:, :-k], R[:, k:]
        ok = np.isfinite(a) & np.isfinite(b)
        acf.append((k, (a[ok] * b[ok]).mean() / var))
    P(f"\n=== {app}: series {S}, within-series var {var:.4f}")
    P("ACF: " + " ".join(f"{k}:{v:+.3f}" for k, v in acf))
    Ym = np.column_stack([np.nanmean(np.where(yrs[None, :] == y, R, np.nan), axis=1) for y in sorted(set(yrs))])
    P("yearly sd: " + " ".join(f"{np.nanstd(Ym[:, j]):.3f}" for j in range(Ym.shape[1])))
    P(pd.DataFrame(Ym, columns=sorted(set(yrs))).corr().round(2).to_string())
OUT.close()
