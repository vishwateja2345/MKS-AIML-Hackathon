"""Extended nested tuning of post-ensemble adjustments: macro shrink, EV shrink, level anchor and weight."""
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
n = len(df)
lm = np.zeros(n); le = np.zeros(n); anc = {k: np.zeros(n) for k in ["m12", "m24", "m36", "m24x"]}
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    s = df.loc[idx, "s"].values; h = df.loc[idx, "h"].values; t = df.loc[idx, "t"].values
    lm[idx] = np.log(MA.multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    le[idx] = np.log(MA.ev_multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    Yf, known = _filled(p, T)
    si = seasonal_index(p, T)
    act = p.active[:, :T + 1]
    for k, L in [("m12", 12), ("m24", 24), ("m36", 36)]:
        a = act[:, T - L + 1:T + 1]
        mean = (Yf[:, T - L + 1:T + 1] * a).sum(1) / np.maximum(a.sum(1), 1)
        des = si[:, p.month_num[T - L + 1:T + 1] - 1].mean(1)
        anc[k][idx] = mean[s] * si[s, p.month_num[t] - 1] / np.maximum(des[s], 0.2)
    anc["m24x"][idx] = anc["m24"][idx]
key = (df.Origin.astype(str) + "|" + df.s.astype(str)).values
codes = pd.factorize(key)[0]
prior = {m: (1.0 if m == members[0] else 0.0) for m in members}
origins = sorted(df.Origin.unique())
a_all = df.actual.values


def lvl_ratio(f, anchor):
    sf = np.bincount(codes, f); sa = np.bincount(codes, anchor)
    r = np.where(sf > 0, sa / np.maximum(sf, 1e-9), 1.0)
    return np.clip(r, 0.3, 3)[codes]


SM = [0.25, 0.5, 0.75, 1.0]; SE = [0.25, 0.5, 0.75, 1.0]; AN = ["m12", "m24", "m36"]; WL = [0.0, 0.1, 0.2, 0.3, 0.4]
for sch in ["lofo", "fwd", "strict"]:
    base = B.nested(df, members, "all", sch, prior=prior).values
    cache = {}
    for sm, se in itertools.product(SM, SE):
        f0 = base * np.exp(sm * lm + se * le)
        for an in AN:
            r = lvl_ratio(f0, anc[an])
            for wl in WL:
                if wl == 0 and an != "m12":
                    continue
                cache[(sm, se, an, wl)] = f0 * r ** wl
    grid = list(cache)
    out = np.zeros(n); chosen = {}
    for o in origins:
        te = (df.Origin == o).values
        if sch == "lofo":
            tr = (df.Origin != o).values
        elif sch == "fwd":
            tr = (df.Origin < o).values
        else:
            T_o = int(df.t[te].min()) - 1
            tr = ((df.Origin < o) & (df.t <= T_o)).values
        if tr.sum() == 0:
            g = (0.5, 0.25, "m12", 0.0)
            f = base[te] * np.exp(0.5 * lm[te] + 0.25 * le[te])
            out[te] = f; chosen[o] = g; continue
        g = min(grid, key=lambda g: np.abs(a_all[tr] - cache[g][tr]).sum())
        chosen[o] = g
        out[te] = cache[g][te]
    print(sch, "chosen:", chosen)
    print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in B.report(df, out, f"ens_{sch}+post").items()})
    best_all = min(grid, key=lambda g: np.abs(a_all - cache[g]).sum())
    print("   in-sample best", best_all, round(wape(a_all, cache[best_all]), 4))
