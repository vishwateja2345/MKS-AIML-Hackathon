import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
res = load_preds(["gbm_v2", "structural", "naive_seasonal"], p)
m = "gbm_v2"
res["age_T"] = (res.t - res.h) - p.first[res.s.values]
res["ageb"] = pd.cut(res.age_T, [-1, 12, 24, 48, 999]).astype(str)
res["hb"] = pd.cut(res.h, [0, 6, 12, 19]).astype(str)
A = res.actual.values; F = res[m].values
base = wape(A, F)
def wopt(a, f):
    ok = f > 0
    if ok.sum() == 0: return 1.0
    r = a[ok] / f[ok]; w = f[ok]; o = np.argsort(r); r, w = r[o], w[o]; c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])
def oracle(keys, F=F):
    Fn = F.copy(); Fr = F.copy()
    for _, idx in res.groupby(keys, observed=True).indices.items():
        a, f = A[idx], F[idx]
        Fn[idx] = f * wopt(a, f)
        sf = f.sum(); Fr[idx] = f * (a.sum() / sf if sf > 0 else 1)
    return wape(A, Fn), wape(A, Fr)
for keys in [["Origin", "Powertrain_Application", "Product_Family"], ["Origin", "Powertrain_Application", "Product_Family", "hb"],
             ["Origin", "Powertrain_Application", "Product_Family", "Region"], ["Origin", "Date", "Powertrain_Application", "Product_Family"],
             ["Origin", "Date", "Powertrain_Application", "Product_Family", "Region"], ["Origin", "Powertrain_Application", "ageb"],
             ["Origin", "Powertrain_Application", "Product_Family", "ageb"], ["Origin", "Product_Family", "hb"], ["Origin", "Region", "hb"]]:
    wo, wr = oracle(keys)
    print(f"{'x'.join(keys):70s} WAPE-opt -> {wo:.4f} (gain {base - wo:+.4f})  ratio-of-sums -> {wr:.4f} (gain {base - wr:+.4f})")
# family-month aggregate decomposition
agg = res.groupby(["Origin", "Date", "Product_Family"])[["actual", m]].sum().reset_index()
print("fam-month WAPE", round(wape(agg.actual, agg[m]), 4))
g = agg.groupby(["Origin", "Product_Family"])[["actual", m]].transform("sum")
print("fam-month WAPE after perfect fam x origin level", round(wape(agg.actual, agg[m] * g.actual / g[m]), 4))
agg["hb"] = pd.cut(agg.groupby("Origin").Date.rank(method="dense"), [0, 6, 12, 19]).astype(str)
g = agg.groupby(["Origin", "Product_Family", "hb"])[["actual", m]].transform("sum")
print("fam-month WAPE after perfect fam x origin x hb level", round(wape(agg.actual, agg[m] * g.actual / g[m]), 4))
# blends with structural / naive
for w in [0.0, 0.1, 0.2, 0.3]:
    f = (1 - w) * res[m] + w * res.structural
    print("blend structural w", w, round(wape(A, f), 4), round(bias(A, f), 4))
# level blend: keep gbm monthly shape, move 19-month level toward structural level
lv = res.groupby(["Origin", "s"])[[m, "structural", "naive_seasonal"]].transform("sum")
for w in [0.1, 0.2, 0.3, 0.5]:
    for alt in ["structural", "naive_seasonal"]:
        k = (lv[alt] / lv[m].replace(0, np.nan)).fillna(1).clip(0.2, 5)
        f = res[m] * k ** w
        print("level-blend", alt, w, round(wape(A, f), 4), round(bias(A, f), 4))
