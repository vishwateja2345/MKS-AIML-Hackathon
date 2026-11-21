"""Round 3: autocorrelation structure of series-specific log deviations (what is the time scale of level drift?)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "acf.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


dh = pd.read_parquet(ROOT / "outputs" / "clean" / "demand_history.parquet", columns=["Date", "SKU_ID", "Region", "Product_Family", "Demand_Model", "Units_Sold"])
sp = pd.read_csv(ROOT / "outputs" / "anomalies" / "series_profile.csv")
mon = sp[(sp.Cycle_Last_12m == "monthly") & (sp.Months_Observed >= 70)][["SKU_ID", "Region"]]
d = dh.merge(mon, on=["SKU_ID", "Region"])
d = d[~((d.Region == "Middle East & Africa"))]
months = sorted(d.Date.unique())
mi = {m: i for i, m in enumerate(months)}
d["t"] = d.Date.map(mi)
keys = d[["SKU_ID", "Region"]].drop_duplicates().reset_index(drop=True)
keys["s"] = np.arange(len(keys))
d = d.merge(keys, on=["SKU_ID", "Region"])
S, T = len(keys), len(months)
Y = np.full((S, T), np.nan)
Y[d.s.values, d.t.values] = d.Demand_Model.values
Y[Y <= 0] = np.nan
L = np.log(Y)
fam = keys.merge(d[["SKU_ID", "Region", "Product_Family"]].drop_duplicates(), on=["SKU_ID", "Region"]).Product_Family.values
reg = keys.Region.values
P(f"series {S}, months {T}, share observed {np.isfinite(L).mean():.3f}")

# remove group x time effects (family x region cross-sectional mean of log demand per month)
R = L.copy()
grp = pd.Series(fam).astype(str) + "|" + pd.Series(reg).astype(str)
for g, rows in grp.groupby(grp).groups.items():
    rows = np.asarray(rows)
    R[rows] = L[rows] - np.nanmean(L[rows], axis=0, keepdims=True)
# series mean removal
R = R - np.nanmean(R, axis=1, keepdims=True)
var = np.nanmean(R ** 2)
P(f"within-series variance after removing group-time effects: {var:.4f} (sd {np.sqrt(var):.4f})")
P("\npooled ACF of series-specific log deviations (monthly-order series, excl. MEA):")
acf = []
for k in range(1, 37):
    a, b = R[:, :-k], R[:, k:]
    ok = np.isfinite(a) & np.isfinite(b)
    acf.append((a[ok] * b[ok]).mean() / var)
P(" ".join(f"{k}:{v:+.3f}" for k, v in enumerate(acf, start=1)))

# yearly means: autocorrelation of yearly series-specific level deviations
yr = np.array([int(m[:4]) for m in months])
Ym = np.column_stack([np.nanmean(np.where(yr[None, :] == y, R, np.nan), axis=1) for y in sorted(set(yr))])
yrs = sorted(set(yr))
P(f"\nyearly mean deviation by year (cols {yrs}); sd per year: " + " ".join(f"{np.nanstd(Ym[:, j]):.3f}" for j in range(Ym.shape[1])))
c = pd.DataFrame(Ym, columns=yrs).corr()
P("correlation of yearly series-specific mean deviations:")
P(c.round(2).to_string())
# the expected sd of a yearly mean from iid noise only: sigma/sqrt(12) with sigma from lag-0 variance (upper bound)
P(f"\nupper bound of iid-noise sd of a yearly mean: {np.sqrt(var / 12):.3f}")
# half-year means
OUT.close()
