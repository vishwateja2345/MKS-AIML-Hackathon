# ICE drift: series-level ratio of last-12 to previous-12 (fixed composition), by fold origin; and realised next-19 vs last-12
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from celeris.panel import get_panel
p = get_panel()
pt = p.att.Powertrain_Application.values
Yi = pd.DataFrame(p.Y[:, :p.T_end + 1].T).interpolate(limit_area="inside").T.values
Yu = p.Yu
for o in ["2023-03", "2023-09", "2024-03", "2024-09", "2025-03"]:
    T = p.mpos[o]
    hz = min(19, p.T_end - T)
    r = []
    for k in ["EV", "ICE", "Universal"]:
        sel = (pt == k) & p.active[:, T - 23:T + 1 + hz].all(1)
        l12 = np.nansum(Yi[sel, T - 11:T + 1]) / 12; p12 = np.nansum(Yi[sel, T - 23:T - 11]) / 12
        fut = np.nansum(Yu[sel, T + 1:T + 1 + hz]) / hz
        r.append(f"{k}: yoy {l12 / p12:.3f} fut/l12 {fut / l12:.3f}")
    print(o, " | ".join(r))
