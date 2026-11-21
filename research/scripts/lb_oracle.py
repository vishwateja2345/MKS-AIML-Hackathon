import time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
res = load_preds(["gbm_v2", "launch", "structural"], p)
m = "gbm_v2"
res["age_T"] = (res.t - res.h) - p.first[res.s.values]
res["ageb"] = pd.cut(res.age_T, [-1, 6, 12, 18, 24, 36, 48, 999]).astype(str)
res["hb"] = pd.cut(res.h, [0, 3, 6, 12, 19]).astype(str)
res["Size"] = p.att.Size_Class.values[res.s.values]
A = res.actual.values; F = res[m].values
base = wape(A, F)
print("base", round(base, 4))
grid = np.exp(np.linspace(np.log(0.6), np.log(1.6), 81))

def wape_opt_mult(a, f):
    # exact weighted-median minimiser of sum |a - k f| over k: k = weighted median of a/f with weights f
    ok = f > 0
    if ok.sum() == 0:
        return 1.0
    r = a[ok] / f[ok]; w = f[ok]
    o = np.argsort(r); r, w = r[o], w[o]
    c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])

def oracle(keys):
    g = res.groupby(keys, observed=True)
    Fn = F.copy()
    Fr = F.copy()
    for _, idx in g.indices.items():
        a, f = A[idx], F[idx]
        k = wape_opt_mult(a, f)
        Fn[idx] = f * k
        sf = f.sum()
        Fr[idx] = f * (a.sum() / sf if sf > 0 else 1)
    return wape(A, Fn), wape(A, Fr), bias(A, Fn)

for keys in [["Origin"], ["Origin", "Product_Family"], ["Origin", "Region"], ["Origin", "Powertrain_Application"],
             ["Origin", "Sales_Channel"], ["Origin", "Customer_Name"], ["Origin", "Intermittency_Class"], ["Origin", "ageb"],
             ["Origin", "hb"], ["Origin", "Product_Family", "Region"], ["Origin", "Customer_Name", "Region"],
             ["Origin", "Powertrain_Application", "Product_Family"], ["Origin", "Date"], ["Origin", "Date", "Product_Family"],
             ["Origin", "Date", "Region"], ["Origin", "Date", "Powertrain_Application"], ["Origin", "Date", "Customer_Name"],
             ["Origin", "Date", "Product_Family", "Region"], ["Origin", "SKU_ID"], ["Origin", "s"],
             ["Intermittency_Class"], ["ageb"], ["Powertrain_Application"], ["Size"], ["hb"]]:
    wo, wr, bo = oracle(keys)
    print(f"{'x'.join(keys):55s} WAPE-opt mult -> {wo:.4f} (gain {base - wo:+.4f}, bias {bo:+.3f})   ratio-of-sums -> {wr:.4f}")

# how concentrated is the bias: contribution of the largest under-forecasts
e = F - A
print("total bias", e.sum() / A.sum())
o = np.argsort(e)
for q in [0.001, 0.005, 0.01, 0.02, 0.05]:
    k = int(q * len(e))
    print(f"top {q*100:.1f}% under-forecast rows contribute bias {e[o[:k]].sum() / A.sum():+.4f}; rest {e[o[k:]].sum()/A.sum():+.4f}")
# median ratio vs mean ratio per series level (19-month sums)
s = res.groupby(["Origin", "s"])[["actual", m]].sum()
r = s.actual / s[m]
print("series-level ratio actual/forecast: mean", round(r.mean(), 3), "median", round(r.median(), 3), "volume-weighted", round(s.actual.sum() / s[m].sum(), 3))
print(r.groupby(level=0).median().round(3).to_dict())
# by month of year
res["mo"] = res.Date.str[5:]
mm = res.groupby("mo")[["actual", m]].sum()
print("actual/forecast by calendar month", (mm.actual / mm[m]).round(3).to_dict())
