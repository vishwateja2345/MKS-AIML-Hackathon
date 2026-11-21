import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
W = np.where(p.active, p.W, np.nan)
mw = pd.Series(np.nanmean(W, 0), index=p.months)
print(mw["2019-12":"2021-01"].round(3).to_dict())
print(mw["2021-03":"2022-12"].round(3).to_dict())
print("overall mean W", np.nanmean(W[:, :94]).round(3), "share W==0", np.nanmean(W[:, :94] == 0).round(4))
# holiday-zero series catch-up month bias
df = load_preds(["gbm_v2"], p)
df["mon"] = df.Date.str[5:].astype(int)
Yf = np.nan_to_num(p.Y)
for reg, hm in [("Europe", 8), ("North America", 7)]:
    rows = np.flatnonzero(p.region == reg)
    hz = []
    for s in rows:
        ys = [t for t in range(p.T_end + 1) if p.month_num[t] == hm and p.active[s, t] and not np.isnan(p.Y[s, t])]
        hz.append(np.mean([p.Y[s, t] == 0 for t in ys]) if ys else 0)
    hz = np.array(hz)
    hol = set(rows[hz >= 0.75])
    g = df[df.s.isin(hol)]
    for mo in [hm - 1, hm, hm + 1, hm + 2]:
        x = g[g.mon == mo]
        print(reg, "holiday-zero series", len(hol), "month", mo, "WAPE", round(wape(x.actual, x.gbm_v2), 4), "bias", round(bias(x.actual, x.gbm_v2), 4), "n", len(x))
