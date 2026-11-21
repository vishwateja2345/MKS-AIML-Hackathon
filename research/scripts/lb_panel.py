"""Group-level error panel on the 15 cached origins: log(actual/GBM) per (origin, group, h) vs signals known at T."""
import warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
from celeris.panel import get_panel
from celeris.backtest import eval_frame
from celeris.models import lb_gbm, macro_adjust as MA
from celeris.models.lb_level import _hist, group_labels

t0 = time.time()
p = get_panel()
H = 19
ORIGS = list(range(32, 75, 3))
pt = p.att.Powertrain_Application.values
evx = p.macro.EV_Adoption_Index.values
lab = group_labels(p, "fampt")
out = []
for T in ORIGS:
    F = lb_gbm.base_forecast(p, T, H)
    fr = eval_frame(p, T)
    fr["g"] = lab[fr.s.values]
    fr["G"] = F[fr.s.values, fr.h.values - 1]
    Yi, ok = _hist(p, T)
    mods = MA.fit_family_models(p, T)
    Mm = MA.multipliers(p, T, H, models=mods, shrink=1.0, min_r2=0.0)
    evb = MA.ev_beta(p, T)
    Me = MA.ev_multipliers(p, T, H, shrink=1.0)
    fr["lm"] = np.log(Mm[fr.s.values, fr.h.values - 1])
    fr["le"] = np.log(Me[fr.s.values, fr.h.values - 1])
    # seasonal-adjusted trailing level of each series (region x family index, 36 months)
    lo = max(0, T - 35)
    mon = p.month_num[lo:T + 1]
    grpRF = pd.Series(p.region).astype(str) + "|" + pd.Series(p.family).astype(str)
    si = np.ones((p.S, 12))
    for gg, rows in grpRF.groupby(grpRF).groups.items():
        rows = np.asarray(rows)
        tot = Yi[rows, lo:T + 1].sum(0)
        if tot.mean() > 0:
            si[rows] = [tot[mon == m].mean() / tot.mean() for m in range(1, 13)]
    L12 = Yi[:, T - 11:T + 1].sum(1) / np.maximum(si[:, p.month_num[T - 11:T + 1] - 1].sum(1), 1e-6)
    Lp = Yi[:, T - 23:T - 11].sum(1) / np.maximum(si[:, p.month_num[T - 23:T - 11] - 1].sum(1), 1e-6)
    fr["Lexp"] = L12[fr.s.values] * si[fr.s.values, p.month_num[fr.t.values] - 1]
    fr["Lp"] = Lp[fr.s.values] * si[fr.s.values, p.month_num[fr.t.values] - 1]
    fr["age"] = T - p.first[fr.s.values]
    agg = fr.groupby(["g", "h"]).agg(A=("actual", "sum"), G=("G", "sum"), Lexp=("Lexp", "sum"), Lp=("Lp", "sum"),
                                     lm=("lm", "mean"), le=("le", "mean"), n=("s", "size"),
                                     young=("age", lambda a: float((a < 24).mean()))).reset_index()
    agg["T"] = T
    out.append(agg)
    print(T, f"{time.time() - t0:.0f}s", flush=True)
D = pd.concat(out, ignore_index=True)
D["y"] = np.log(D.A / D.G)                 # what a perfect group multiplier would be (log)
D["gg"] = np.log(D.G / D.Lexp)             # GBM implied growth vs seasonal-adjusted trailing level
D["ga"] = np.log(D.A / D.Lexp)             # actual growth
D["mom"] = np.log(D.Lexp / D.Lp)
D["pt"] = D.g.str.split("|").str[1]
D["fam"] = D.g.str.split("|").str[0]
D.to_csv("scratch/lb_grp_panel.csv", index=False)
print(D.groupby("T")[["y", "gg", "ga", "lm", "le", "mom"]].mean().round(3))
for k in ["EV", "ICE", "Universal"]:
    d = D[D.pt == k]
    w = d.A
    print(k, "corr(y, .)", {c: round(np.corrcoef(d.y, d[c])[0, 1], 3) for c in ["gg", "lm", "le", "mom", "young"]})
