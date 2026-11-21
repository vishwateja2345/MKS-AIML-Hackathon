import warnings, time
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris.models import macro_adjust as MA
from celeris import config as C
p = get_panel()
res = load_preds(["gbm_v2"], p)
m = "gbm_v2"
for o in C.BACKTEST_ORIGINS:
    T = p.mpos[o]
    mods = MA.fit_family_models(p, T)
    print(o, {k[:10]: (round(v["partial_r2"], 2), v["indicator"][:8], v["lag"], round(v["beta"], 4)) for k, v in mods.items()})
t0 = time.time()
MODS = {o: MA.fit_family_models(p, p.mpos[o]) for o in C.BACKTEST_ORIGINS}
def apply(shrink, min_r2):
    out = res[m].values.copy()
    for o in C.BACKTEST_ORIGINS:
        T = p.mpos[o]
        M = MA.multipliers(p, T, 19, models=MODS[o], shrink=shrink, min_r2=min_r2)
        idx = np.flatnonzero(res.Origin.values == o)
        out[idx] = res[m].values[idx] * M[res.s.values[idx], res.h.values[idx] - 1]
    return out
def rep(f, lab):
    agg = res.assign(f=f).groupby(["Origin", "Date", "Product_Family"])[["actual", "f"]].sum()
    pf = [round(wape(g.actual, f[g.index]), 4) for _, g in res.groupby("Origin")]
    print(f"{lab:28s} WAPE {wape(res.actual, f):.4f} bias {bias(res.actual, f):+.4f} fam-month {wape(agg.actual, agg.f):.4f} folds {pf}")
rep(res[m].values, "gbm_v2")
for mr in [0.0, 0.05, 0.15, 0.3]:
    for sh in [0.25, 0.5, 0.75, 1.0]:
        rep(apply(sh, mr), f"macro sh={sh} min_r2={mr}")
print(time.time() - t0)
