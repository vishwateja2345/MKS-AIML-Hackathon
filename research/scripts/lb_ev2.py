import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris import config as C
p = get_panel()
res = load_preds(["gbm_v2", "structural"], p)
m = "gbm_v2"
pt = p.att.Powertrain_Application.values
evx = p.macro.EV_Adoption_Index.values
Yf = np.nan_to_num(p.Y)
for o in C.BACKTEST_ORIGINS:
    T = p.mpos[o]
    g = res[res.Origin == o]
    for k in ["EV", "ICE", "Universal"]:
        gg = g[g.Powertrain_Application == k]
        ser = np.unique(gg.s.values)
        lvl = Yf[ser, T - 11:T + 1].sum() / 12
        fc = gg.groupby("h")[[m, "actual", "structural"]].sum()
        # ratio of forecast mean (h 1-19) to trailing level of the same series
        print(o, k, "n", len(ser), "trail lvl %.0f" % lvl, "gbm/lvl %.3f" % (fc[m].mean() / lvl), "act/lvl %.3f" % (fc.actual.mean() / lvl),
              "struct/lvl %.3f" % (fc.structural.mean() / lvl),
              "EVidx T %.1f mean(T+1..T+19) %.1f  d=%.1f" % (evx[T], evx[T + 1:T + 20].mean(), evx[T + 1:T + 20].mean() - evx[T - 11:T + 1].mean()))
