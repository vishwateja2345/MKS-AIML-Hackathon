import numpy as np, pandas as pd
from celeris.panel import get_panel
p = get_panel()
months = np.array(p.months)
Y = np.where(p.active, p.Y, np.nan)
pt = p.att.Powertrain_Application.values
rows = []
for i in range(0, p.T_end + 1):
    r = {"m": months[i]}
    for k in ["EV", "ICE", "Universal"]:
        sel = pt == k
        r[k] = np.nansum(Y[sel, i])
        r[k + "_n"] = int(p.active[sel, i].sum())
    rows.append(r)
d = pd.DataFrame(rows).set_index("m")
d12 = d[["EV", "ICE", "Universal"]].rolling(12).sum()
print((d12.iloc[11::3] / 1000).round(1).assign(EV_n=d.EV_n.iloc[11::3], ICE_n=d.ICE_n.iloc[11::3], U_n=d.Universal_n.iloc[11::3]).to_string())
# EV per active series level
