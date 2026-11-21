# Monthly fixed-composition EV / ICE aggregates (series active 2023-01..2026-10, excl. MEA), deseasonalised by
# 12-month centred MA, vs EV adoption index at lags 0-6: which lag / functional form fits?
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from celeris.panel import get_panel
p = get_panel()
pt = p.att.Powertrain_Application.values
ev = p.macro.EV_Adoption_Index.values
Yi = pd.DataFrame(p.Y[:, :p.T_end + 1].T).interpolate(limit_area="inside").T.values
lo = p.mpos["2023-01"]
cols = np.arange(lo, p.T_end + 1)
mon = p.month_num[cols]
for k in ["EV", "ICE", "Universal"]:
    sel = (pt == k) & p.active[:, cols].all(1) & (p.region != "Middle East & Africa") & (p.first <= lo - 12)
    agg = np.nansum(Yi[sel][:, cols], 0)
    y = np.log(agg)
    D = np.column_stack([(mon == m).astype(float) for m in range(2, 13)])
    res = []
    for L in range(0, 9):
        x = np.log(ev[cols - L])
        for form in ["lvl"]:
            X = np.column_stack([np.ones(len(y)), D, x])
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            r = y - X @ b
            res.append((round(1 - r.var() / (y - np.column_stack([np.ones(len(y)), D]) @ np.linalg.lstsq(np.column_stack([np.ones(len(y)), D]), y, rcond=None)[0]).var(), 3), L, round(b[-1], 2)))
        # with trend
        X = np.column_stack([np.ones(len(y)), D, np.arange(len(y)), x])
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        r = y - X @ b
        res[-1] = res[-1] + (round(float(r.std()), 4), round(b[-1], 2))
    print(k, sel.sum(), sorted(res, reverse=True)[:4])
