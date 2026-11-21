"""Does the gbm_v2 19-month total systematically over/under-react to recent signals? (log-ratio regression, per fold)"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape
from celeris.models.ei_features import _filled
pd.set_option("display.width", 250)
p = get_panel()
df = load_preds(["gbm_v2"], p)
sku = pd.factorize(p.att.SKU_ID)[0]
rows = []
for o, g in df.groupby("Origin"):
    T = p.mpos[o]
    Yf, known = _filled(p, T)
    a = g.groupby("s").agg(act=("actual", "sum"), gbm=("gbm_v2", "sum"), n=("h", "size"))
    a = a[(a.n == 19)]
    s = a.index.values
    ok = p.first[s] <= T - 35
    a, s = a[ok], s[ok]
    m = lambda lo, hi: Yf[s, max(lo, 0):hi + 1].mean(1) + 0.5
    r = pd.DataFrame({"Origin": o, "act": a.act.values + 1, "gbm": a.gbm.values + 1,
                      "m12": m(T - 11, T), "m3": m(T - 2, T), "m6": m(T - 5, T), "p12": m(T - 23, T - 12), "m36": m(T - 35, T)})
    rows.append(r)
R = pd.concat(rows, ignore_index=True)
R["y"] = np.log(R.act / R.gbm)
R["x_gbm_m12"] = np.log(R.gbm / 19 / R.m12)
R["x_m3"] = np.log(R.m3 / R.m12)
R["x_m6"] = np.log(R.m6 / R.m12)
R["x_yoy"] = np.log(R.m12 / R.p12)
R["x_m36"] = np.log(R.m36 / R.m12)
X = ["x_gbm_m12", "x_m3", "x_m6", "x_yoy", "x_m36"]
for o, g in list(R.groupby("Origin")) + [("ALL", R)]:
    A = np.column_stack([np.ones(len(g))] + [g[c] for c in X])
    b = np.linalg.lstsq(A, g.y.values, rcond=None)[0]
    print(o, "n", len(g), dict(zip(["c"] + X, b.round(3))))
