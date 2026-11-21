import time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
t0 = time.time()
from celeris.panel import get_panel
from celeris.backtest import load_preds, compare, wape, bias
p = get_panel()
print("panel load", round(time.time() - t0, 1), "s; S", p.S, "M", p.M)
names = ["gbm_v2", "gbm_v1", "structural", "naive_seasonal", "ets_damped", "seasonal_ma", "launch"]
res = load_preds(names, p)
print(len(res), "rows")
print(compare(res, ["gbm_v2", "structural", "naive_seasonal", "ets_damped"]).round(4).T)
m = "gbm_v2"
res["age_T"] = (res.t - res.h) - p.first[res.s.values]
res["ageb"] = pd.cut(res.age_T, [-1, 6, 12, 18, 24, 36, 48, 999])
def tab(g):
    return pd.Series({"wape": wape(g.actual, g[m]), "bias": bias(g.actual, g[m]), "act_share": g.actual.sum() / res.actual.sum()})
for col in ["Origin", "Product_Family", "Region", "Sales_Channel", "ageb", "Powertrain_Application", "Intermittency_Class"]:
    print(res.groupby(col).apply(tab).round(4))
# bias by origin x family
fb = res.groupby(["Origin", "Product_Family"])[["actual", m]].sum()
print(((fb[m] - fb.actual) / fb.actual).unstack(0).round(3))
fb = res.groupby(["Origin", "Region"])[["actual", m]].sum()
print(((fb[m] - fb.actual) / fb.actual).unstack(0).round(3))
fb = res.groupby(["Origin", "Powertrain_Application"])[["actual", m]].sum()
print(((fb[m] - fb.actual) / fb.actual).unstack(0).round(3))
# bias by horizon bucket and origin
res["hb"] = pd.cut(res.h, [0, 3, 6, 12, 19])
fb = res.groupby(["Origin", "hb"])[["actual", m]].sum()
print(((fb[m] - fb.actual) / fb.actual).unstack(0).round(3))
# total by month ratio
fb = res.groupby(["Origin", "Date"])[["actual", m]].sum()
print((fb.actual / fb[m]).unstack(0).round(3).to_string())
# oracle rescaling
for keys in [["Origin"], ["Origin", "Product_Family"], ["Origin", "Product_Family", "Region"], ["Origin", "Date", "Product_Family"], ["Origin", "s"]]:
    g = res.groupby(keys)[["actual", m]].transform("sum")
    f = res[m] * (g.actual / g[m].replace(0, np.nan)).fillna(1)
    print("oracle rescale by", keys, "->", round(wape(res.actual, f), 4))
# constant multiplier sweep
for k in [0.97, 0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.07]:
    print("x", k, round(wape(res.actual, res[m] * k), 4), " per-fold:", [round(wape(g.actual, g[m] * k), 4) for _, g in res.groupby("Origin")])
print("done", round(time.time() - t0, 1))
