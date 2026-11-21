import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
res = load_preds(["gbm_v2"])
res["PT"] = p.att.Powertrain_Application.values[res.s.values]
m = "gbm_v2"
print("base", round(wape(res.actual, res[m]), 4))
for keys in [["Origin"], ["Origin", "Date"], ["Origin", "Product_Family"], ["Origin", "PT"], ["Origin", "Product_Family", "Region"],
             ["Origin", "Date", "Product_Family"], ["Origin", "Date", "Product_Family", "Region"], ["Origin", "PT", "Product_Family", "Region"],
             ["Origin", "Customer_Name", "Region"], ["Origin", "s"]]:
    g = res.groupby(keys)[["actual", m]].transform("sum")
    f = res[m] * (g.actual / g[m].replace(0, np.nan)).fillna(1)
    print("oracle rescale by", keys, "->", round(wape(res.actual, f), 4))
# Y vs Yu differences
d = np.where(p.active[:, :p.T_end+1], p.Y[:, :p.T_end+1] - p.Yu[:, :p.T_end+1], np.nan)
months = np.array(p.months[:p.T_end+1])
tot = np.nansum(np.abs(d), 0); totu = np.nansum(np.where(p.active[:, :p.T_end+1], p.Yu[:, :p.T_end+1], 0), 0)
big = np.argsort(-tot / totu)[:15]
for i in sorted(big):
    print(months[i], "sum|Y-Yu|/Yu", round(tot[i] / totu[i], 3), "sum(Y-Yu)/Yu", round(np.nansum(d[:, i]) / totu[i], 3))
print("overall sum|Y-Yu|/Yu 2023-04+:", np.nansum(np.abs(d[:, 51:])) / totu[51:].sum())
