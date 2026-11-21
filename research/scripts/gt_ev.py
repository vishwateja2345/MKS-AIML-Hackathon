# EV demand vs EV adoption index: fixed-composition EV aggregate (series active over window) log-level vs index.
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from celeris.panel import get_panel
p = get_panel()
pt = p.att.Powertrain_Application.values
months = np.array(p.months)
ev = p.macro.EV_Adoption_Index.values
Yi = pd.DataFrame(p.Y[:, :p.T_end + 1].T).interpolate(limit_area="inside").T.values
for lo_m in ["2022-01", "2023-01", "2024-01"]:
    lo = p.mpos[lo_m]
    cols = np.arange(lo, p.T_end + 1)
    for k in ["EV", "ICE", "Universal"]:
        sel = (pt == k) & p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
        agg = np.nansum(Yi[sel][:, cols], 0)
        a12 = pd.Series(agg).rolling(12).mean().values
        # yoy of rolling-12 vs yoy change of EV index (rolling 12)
        e12 = pd.Series(ev[cols]).rolling(12).mean().values
        idx = np.arange(11, len(cols), 6)
        print(lo_m, k, sel.sum(), [(months[cols[i]], round(a12[i] / a12[11], 3), round(e12[i], 1)) for i in idx])
