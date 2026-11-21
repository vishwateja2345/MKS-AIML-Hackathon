import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, compare
p = get_panel()
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
res = load_preds(["gbm_v2", "gbm_v1", "structural", "naive_seasonal"])
print(compare(res, ["gbm_v2", "gbm_v1", "structural", "naive_seasonal"]).round(4))
# W distribution
W = p.W; act = p.active
print("W on active months: quantiles", np.quantile(W[act], [0, .01, .05, .5, 1]))
print("share W<1:", (W[act] < 1).mean(), " W==0:", (W[act] == 0).mean())
months = np.array(p.months)
tot = np.nansum(np.where(act, p.Y, 0), 0)
totu = np.nansum(np.where(act, p.Yu, 0), 0)
for i in range(0, p.T_end + 1):
    if i % 3 == 0:
        wl = W[:, i][act[:, i]]
        print(months[i], int(tot[i]), int(totu[i]), "nser", act[:, i].sum(), "meanW %.3f" % wl.mean())
