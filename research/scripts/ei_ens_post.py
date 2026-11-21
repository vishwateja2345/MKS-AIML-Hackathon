"""Post-ensemble adjustments, with every tuning constant chosen on folds other than the scored one (LOFO) or on
earlier folds only (fwd): family macro multiplier, EV multiplier, level shrink toward the series' 24-month mean."""
import sys, itertools, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape
from celeris.models import ei_blend as B
from celeris.models import macro_adjust as MA
from celeris.models.ei_features import _filled
from celeris.models.baselines import seasonal_index
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
lm = np.zeros(len(df)); le = np.zeros(len(df)); m24 = np.zeros(len(df))
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    s = df.loc[idx, "s"].values; h = df.loc[idx, "h"].values; t = df.loc[idx, "t"].values
    lm[idx] = np.log(MA.multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    le[idx] = np.log(MA.ev_multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    Yf, known = _filled(p, T)
    si = seasonal_index(p, T)
    act = p.active[:, :T + 1]
    a = act[:, T - 23:T + 1]
    mean24 = (Yf[:, T - 23:T + 1] * a).sum(1) / np.maximum(a.sum(1), 1)
    des = si[:, p.month_num[T - 23:T + 1] - 1].mean(1)
    m24[idx] = mean24[s] * si[s, p.month_num[t] - 1] / np.maximum(des[s], 0.2)
df["m24"] = m24
prior = {m: (1.0 if m == members[0] else 0.0) for m in members}
ens = {sch: B.nested(df, members, "all", sch, prior=prior).values for sch in ["lofo", "fwd"]}
key = df.Origin.astype(str) + "|" + df.s.astype(str)
grid = list(itertools.product([0.0, 0.25, 0.5, 0.75], [0.0, 0.25, 0.5, 0.75], [0.0, 0.1, 0.2, 0.3]))


def adjusted(base, sm, se, wl):
    f = base * np.exp(sm * lm + se * le)
    if wl > 0:
        tmp = pd.DataFrame({"k": key, "f": f, "m": m24})
        gs = tmp.groupby("k")[["f", "m"]].transform("sum")
        ratio = (gs.m / gs.f.replace(0, np.nan)).fillna(1).clip(0.3, 3).values
        f = f * ratio ** wl
    return f


origins = sorted(df.Origin.unique())
for sch in ["lofo", "fwd"]:
    base = ens[sch]
    cache = {g: adjusted(base, *g) for g in grid}
    out = np.zeros(len(df)); chosen = {}
    for o in origins:
        te = (df.Origin == o).values
        tr = (df.Origin != o).values if sch == "lofo" else (df.Origin < o).values
        if tr.sum() == 0:
            g = (0.0, 0.0, 0.0)
        else:
            a = df.actual.values[tr]
            g = min(grid, key=lambda g: np.abs(a - cache[g][tr]).sum())
        chosen[o] = g
        out[te] = cache[g][te]
    print(sch, "chosen (macro, ev, lvl):", chosen)
    print(B.report(df, out, f"ens_{sch}+post"))
    for g in [(0, 0, 0), (0.5, 0.25, 0), (0.5, 0.5, 0), (0.5, 0.25, 0.1), (0.5, 0.5, 0.2), (0.75, 0.5, 0.1)]:
        print("   fixed", g, {k: round(v, 4) if isinstance(v, float) else v for k, v in B.report(df, cache[g], "x").items()})
