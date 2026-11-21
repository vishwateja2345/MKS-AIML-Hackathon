"""EV / young-series level dynamics (cheap analysis)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
p = get_panel()
pt = p.att.Powertrain_Application.values
Y = np.nan_to_num(p.Yu)
yrs = p.year_num
tab = {}
for k in ["EV", "ICE", "Universal"]:
    tot = Y[pt == k].sum(0)
    tab[k] = pd.Series(tot[:94], index=p.months[:94]).groupby(yrs[:94]).sum()
    # number of active series per year
    tab[k + "_n"] = pd.Series(p.active[pt == k][:, :94].sum(0), index=p.months[:94]).groupby(yrs[:94]).mean()
print(pd.DataFrame(tab).round(0))
ev = p.macro["EV_Adoption_Index"]
print(ev.iloc[::6].round(1).to_dict())
# per-SKU-age profile for EV
df = load_preds(["gbm_v2"], p)
df["pt"] = pt[df.s.values]
df["age"] = df.t.values - df.h.values - p.first[df.s.values]
df["ageb"] = pd.cut(df.age, [-1, 12, 24, 36, 60, 999])
print(df.groupby(["Origin", "pt"]).apply(lambda g: pd.Series({"wape": wape(g.actual, g.gbm_v2), "bias": bias(g.actual, g.gbm_v2), "act": g.actual.sum()})).unstack().round(3))
print(df[df.pt == "EV"].groupby(["Origin", "ageb"]).apply(lambda g: bias(g.actual, g.gbm_v2)).unstack().round(3))
print(df[df.pt == "EV"].groupby(["Origin", "ageb"]).size().unstack())
