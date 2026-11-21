import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
res = load_preds(["gbm_v2"])
res["T"] = res.Origin.map(p.mpos)
res["age"] = res["T"].values - p.first[res.s.values]
res["ae"] = (res.actual - res.gbm_v2).abs()
tot_ae = res.ae.sum()
def summ(g):
    return pd.Series({"wape": wape(g.actual, g.gbm_v2), "bias": bias(g.actual, g.gbm_v2), "act_share": g.actual.sum() / res.actual.sum(), "err_share": g.ae.sum() / tot_ae, "n": len(g)})
res["agebkt"] = pd.cut(res.age, [-1, 6, 12, 24, 36, 60, 200])
print(res.groupby("agebkt", observed=True).apply(summ).round(4))
print(res.groupby(["Origin", "agebkt"], observed=True).apply(summ).round(3).unstack(0)["bias"])
res["hb"] = pd.cut(res.h, [0, 3, 6, 12, 19])
print(res.groupby(["Origin", "hb"], observed=True).apply(summ).round(3).unstack(1)[["wape", "bias"]])
print(res.groupby("Region").apply(summ).round(4))
print(res.groupby("Product_Family").apply(summ).round(4))
print(res.groupby(["Origin","Powertrain_Application"]).apply(summ).round(3).unstack(1)["bias"])
z = res.actual == 0
print("zero-actual rows share", z.mean().round(3), "err share", (res.ae[z].sum()/tot_ae).round(3), "pred mean on zero", res.gbm_v2[z].mean().round(2))
pz = res.gbm_v2 < 0.5
print("pred~0 rows", pz.mean().round(3), "err share", (res.ae[pz].sum()/tot_ae).round(3))
# series level: 19-month total level error share
s = res.groupby(["Origin", "s"])[["actual", "gbm_v2"]].sum()
print("series-total WAPE", wape(s.actual, s.gbm_v2))
# ratio of pred to actual totals per fold and family-month
for o, g in res.groupby("Origin"):
    a = g.groupby("t")[["actual", "gbm_v2"]].sum()
    print(o, "monthly total ratio pred/act", (a.gbm_v2 / a.actual).round(3).values)
