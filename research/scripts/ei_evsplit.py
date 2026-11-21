"""Split the post-processing gain by powertrain; EV-specific level handling vs. the joint anchor."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape, bias
from celeris.models import ei_blend as B, ei_post as P
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
n = len(df)
ens = B.nested(df, members, "all", "lofo").values
lm = np.zeros(n); le = np.zeros(n); A = {W: np.zeros(n) for W in (12, 24, 48)}; okm = {W: np.zeros(n, bool) for W in (12, 24, 48)}
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]; g = df.loc[idx]; s, h = g.s.values, g.h.values
    lm[idx] = P.macro_log_mult(p, T, 19)[s, h - 1]
    le[idx] = P.ev_log_mult(p, T, 19)[s, h - 1]
    for W in A:
        a, ok = P.level_anchor(p, T, 19, window=W)
        A[W][idx] = a[s, h - 1]; okm[W][idx] = ok[s]
codes = pd.factorize(df.Origin.astype(str) + "|" + df.s.astype(str))[0]
def anch(f, W, w):
    sf = np.bincount(codes, f); sa = np.bincount(codes, A[W])
    r = np.clip(np.where(sf > 0, sa / np.maximum(sf, 1e-9), 1.0), 0.3, 3)[codes]
    return np.where(okm[W], f * r ** w, f)
pt = p.att.Powertrain_Application.values[df.s.values]
isev = pt == "EV"
act = df.actual.values
def show(name, f):
    r = B.report(df, f, name)
    r.update({f"W_{k}": wape(act[pt == k], f[pt == k]) for k in ["EV", "ICE", "Universal"]})
    r.update({f"B_{k}": bias(act[pt == k], f[pt == k]) for k in ["EV"]})
    return r
rows = [show("ens", ens), show("ens macro.5 ev.25", ens * np.exp(0.5 * lm + 0.25 * le)),
        show("ens macro.5 ev1 anc48@.2", anch(ens * np.exp(0.5 * lm + 1.0 * le), 48, 0.2))]
base = ens * np.exp(0.5 * lm)
for w_non in [0.0, 0.1, 0.2]:
    nonev = anch(base, 48, w_non)
    for se, W_ev, w_ev in [(0.25, 48, 0.0), (1.0, 48, 0.2), (1.0, 12, 0.5), (1.0, 12, 1.0), (1.0, 24, 0.5), (1.0, 24, 1.0), (0.5, 12, 1.0), (0.5, 24, 1.0), (0.0, 12, 1.0), (0.0, 24, 1.0)]:
        evf = anch(ens * np.exp(0.5 * lm + se * le), W_ev, w_ev)
        f = np.where(isev, evf, nonev)
        rows.append(show(f"non-EV anc48@{w_non} | EV ev{se} anc{W_ev}@{w_ev}", f))
print(pd.DataFrame(rows).set_index("name").round(4).to_string())
