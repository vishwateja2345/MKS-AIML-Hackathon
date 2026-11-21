"""Group-level diagnostics: per origin x (family x PT): actual vs GBM vs trailing level; macro deltas."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris import config as C
p = get_panel()
res = load_preds(["gbm_v2"], p)
m = "gbm_v2"
pt = p.att.Powertrain_Application.values
res["grp"] = res.Product_Family.str[:5] + "|" + res.Powertrain_Application
Yf = np.nan_to_num(p.Y)
mac = p.macro
rows = []
def wopt(a, f):
    ok = f > 0
    r = a[ok] / f[ok]; w = f[ok]; o = np.argsort(r); r, w = r[o], w[o]; c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])
for o in C.BACKTEST_ORIGINS:
    T = p.mpos[o]
    g = res[res.Origin == o]
    for k, gg in g.groupby("grp"):
        ser = np.unique(gg.s.values)
        L12 = Yf[ser, T - 11:T + 1].sum() / 12
        L6 = Yf[ser, T - 5:T + 1].sum() / 6
        Lp = Yf[ser, T - 23:T - 11].sum() / 12
        rows.append(dict(o=o, grp=k, n=len(ser), A_L=gg.actual.sum() / 19 / L12, G_L=gg[m].sum() / 19 / L12,
                         AG=gg.actual.sum() / gg[m].sum(), Wopt=wopt(gg.actual.values, gg[m].values), mom12=L12 / max(Lp, 1),
                         dPMI=mac.ISM_Manufacturing_PMI.values[T - 1:T + 18].mean() - mac.ISM_Manufacturing_PMI.values[T - 13:T - 1].mean(),
                         dNVO=mac.New_Vehicle_Orders_Index.values[T - 2:T + 17].mean() - mac.New_Vehicle_Orders_Index.values[T - 14:T - 2].mean(),
                         dEV=mac.EV_Adoption_Index.values[T + 1:T + 20].mean() - mac.EV_Adoption_Index.values[T - 11:T + 1].mean(),
                         share=gg.actual.sum() / g.actual.sum()))
D = pd.DataFrame(rows)
print(D.round(3).to_string())
D.to_csv("scratch/lb_grp.csv", index=False)
# correlation of log(AG) with features across origin x group
D["lAG"] = np.log(D.AG); D["lW"] = np.log(D.Wopt); D["lmom"] = np.log(D.mom12); D["lGL"] = np.log(D.G_L)
for k in ["EV", "ICE", "Universal"]:
    d = D[D.grp.str.endswith(k)]
    print(k, d[["lAG", "lW", "lmom", "lGL", "dPMI", "dNVO", "dEV"]].corr().round(2).loc[["lAG", "lW"]])
