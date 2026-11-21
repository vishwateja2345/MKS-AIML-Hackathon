"""Round 3: do series-specific level deviations share a component within groupings not yet used for pooling?
Leave-one-out correlation of 3-month block deviations (relative to family x region path and the series mean)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "shared.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


dh = pd.read_parquet(ROOT / "outputs" / "clean" / "demand_history.parquet", columns=["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel", "Demand_Model"])
sp = pd.read_csv(ROOT / "outputs" / "anomalies" / "series_profile.csv")
sm = pd.read_csv(ROOT / "outputs" / "clean" / "sku_master_clean.csv").set_index("SKU_ID")
months = sorted(dh.Date.unique())
mi = {m: i for i, m in enumerate(months)}
mon = sp[(sp.Cycle_Last_12m == "monthly") & (sp.Months_Observed >= 60) & (sp.Region != "Middle East & Africa")][["SKU_ID", "Region"]]
d = dh.merge(mon, on=["SKU_ID", "Region"])
d = d[d.SKU_ID.map(sm.Powertrain_Application) == "Universal"]
keys = d[["SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel"]].drop_duplicates(["SKU_ID", "Region"]).reset_index(drop=True)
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
# 3-month block means
nb = T // 3
B = np.stack([np.nanmean(R[:, 3 * j:3 * j + 3], axis=1) for j in range(nb)], axis=1)
keys["size"] = keys.SKU_ID.map(sm.Size_Class)
keys["fam"] = keys.Product_Family
keys["sku"] = keys.SKU_ID
keys["cust"] = keys.Customer_Name
keys["cust_reg"] = keys.Customer_Name + "|" + keys.Region
keys["cust_fam"] = keys.Customer_Name + "|" + keys.Product_Family
keys["sku_all"] = keys.SKU_ID
keys["size_fam"] = keys["size"].astype(str) + "|" + keys.Product_Family
keys["chan_reg"] = keys.Sales_Channel + "|" + keys.Region
keys["fam_chan"] = keys.Product_Family + "|" + keys.Sales_Channel
keys["cust_chan"] = keys.Customer_Name + "|" + keys.Sales_Channel


def loo_corr(col):
    g = keys[col].values
    xs, ys = [], []
    for val, rows in pd.Series(range(S)).groupby(g).groups.items():
        rows = np.asarray(list(rows))
        if len(rows) < 3:
            continue
        sub = B[rows]
        tot = np.nansum(sub, axis=0)
        cnt = np.isfinite(sub).sum(0)
        for i, r in enumerate(rows):
            m = (tot - np.nan_to_num(sub[i])) / np.maximum(cnt - np.isfinite(sub[i]), 1)
            ok = np.isfinite(sub[i]) & ((cnt - np.isfinite(sub[i])) >= 2)
            xs.append(sub[i][ok])
            ys.append(m[ok])
    x, y = np.concatenate(xs), np.concatenate(ys)
    return np.corrcoef(x, y)[0, 1], len(x)


P(f"Universal monthly series {S}; 3-month blocks {nb}")
for col in ["sku", "cust_reg", "cust", "cust_fam", "cust_chan", "size_fam", "chan_reg", "fam_chan", "fam"]:
    c, n = loo_corr(col)
    P(f"{col:10s} LOO corr of block deviations with group mean of the others: {c:+.3f}  (n={n:,}; groups {keys[col].nunique()})")
OUT.close()
