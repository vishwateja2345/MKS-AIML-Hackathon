import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250)
from celeris.panel import get_panel
p = get_panel()
T = p.T_end
Y = p.history(T, "Y")[:, :T + 1].astype(float)
act = p.active[:, :T + 1]
pt = p.att.Powertrain_Application.values
months = np.array(p.months[:T + 1])
# series complete from 2021-01 to 2026-10 (avoid COVID)
lo = p.mpos["2020-11"]
cols = np.arange(lo, T + 1)          # 72 months = 6 "years" of 12 starting Nov 2020
ok = act[:, cols].all(1) & ~np.isnan(Y[:, cols]).any(1)
Yc = Y[ok][:, cols]
grp = pd.Series(p.family[ok]).astype(str) + "|" + pd.Series(p.region[ok]).astype(str) + "|" + pd.Series(pt[ok]).astype(str)
print("complete series", ok.sum(), "groups", grp.nunique())
nY = Yc.shape[1] // 12
ann = Yc[:, :nY * 12].reshape(len(Yc), nY, 12).sum(2)       # annual totals [s, y]
# group totals
G = np.zeros_like(ann)
for g, idx in grp.groupby(grp).groups.items():
    idx = np.asarray(idx)
    G[idx] = ann[idx].sum(0)
share = np.log(ann / G)
cnt = grp.map(grp.value_counts()).values
m = cnt >= 5
print("series in groups >=5:", m.sum())
for k in range(1, nY):
    d = share[m, k:] - share[m, :-k]
    print(f"lag {k} years: var of log-share change {np.var(d):.4f}  (sd {np.std(d):.3f})")
# also raw (not group-deflated) annual log level changes
raw = np.log(ann)
for k in range(1, nY):
    d = raw[m, k:] - raw[m, :-k]
    print(f"lag {k}: raw log level change var {np.var(d):.4f}")
# monthly noise: within-year CV after removing annual level, by region-month seasonal
# Also: compare predictors of next-year share: last year's share vs mean of all previous years
for y in range(2, nY):
    tgt = share[m, y]
    p1 = share[m, y - 1]
    pall = np.log(np.exp(share[m, :y]).mean(1))
    p2 = np.log(np.exp(share[m, max(0, y - 2):y]).mean(1))
    print(f"year {y}: mse last-year {np.mean((tgt-p1)**2):.4f}  last-2 {np.mean((tgt-p2)**2):.4f}  all-prev({y}) {np.mean((tgt-pall)**2):.4f}")
