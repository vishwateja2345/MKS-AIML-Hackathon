import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
p = get_panel()
res = load_preds(["gbm_v2"], p)
m = "gbm_v2"
res["age_T"] = (res.t - res.h) - p.first[res.s.values]
res["ageb"] = pd.cut(res.age_T, [-1, 12, 24, 36, 48, 999]).astype(str)
def wb(g):
    return pd.Series({"wape": wape(g.actual, g[m]), "bias": bias(g.actual, g[m]), "vol": g.actual.sum()})
print(res.groupby(["Powertrain_Application", "Origin"]).apply(wb).unstack(1).round(3).to_string())
print(res[res.Powertrain_Application == "EV"].groupby(["ageb", "Origin"]).apply(wb).unstack(1).round(3).to_string())
print(res.groupby(["Powertrain_Application", "Product_Family"]).actual.sum().unstack(0).round(0))
# EV share of total by month; EV series count; fixed composition EV index vs EV_Adoption_Index
pt = p.att.Powertrain_Application.values
Yu = np.where(p.active, np.nan_to_num(p.Yu), 0)[:, :p.T_end + 1]
months = np.array(p.months[:p.T_end + 1])
ev = Yu[pt == "EV"].sum(0); ice = Yu[pt == "ICE"].sum(0); uni = Yu[pt == "Universal"].sum(0)
nev = p.active[pt == "EV", :p.T_end + 1].sum(0)
mac = p.macro.iloc[:p.T_end + 1]
df = pd.DataFrame({"ev": ev, "ice": ice, "uni": uni, "nev": nev, "ev_sh": ev / (ev + ice + uni), "ev_uni": ev / uni, "ice_uni": ice / uni,
                   "EVidx": mac.EV_Adoption_Index.values, "fuel": mac.Fuel_Price_Index.values}, index=months)
# fixed composition: EV series active through 2022-01..2026-10
c = (months >= "2022-01")
full = p.active[:, :p.T_end + 1][:, c].all(1)
for k in ["EV", "ICE", "Universal"]:
    df["fix_" + k] = np.r_[np.full((~c).sum(), np.nan), Yu[(pt == k) & full][:, c].sum(0)]
print("fixed-composition counts", {k: int(((pt == k) & full).sum()) for k in ["EV", "ICE", "Universal"]})
df["fix_ev_uni"] = df.fix_EV / df.fix_Universal
df["fix_ice_uni"] = df.fix_ICE / df.fix_Universal
r = df.rolling(12).mean()
print(r.iloc[::3][["ev_sh", "ev_uni", "ice_uni", "fix_ev_uni", "fix_ice_uni", "EVidx", "fuel", "nev"]].round(3).to_string())
