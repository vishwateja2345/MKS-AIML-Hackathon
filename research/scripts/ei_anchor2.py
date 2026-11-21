"""Anchor variants on the LOFO ensemble x macro .5: window, EV shrink, CV/age-dependent weight (nested choice)."""
import sys, itertools, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape
from celeris.models import ei_blend as B
from celeris.models import macro_adjust as MA
from celeris.models.ei_features import _filled, FeatureBuilder
from celeris.models.baselines import seasonal_index
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
n = len(df)
fb = FeatureBuilder(p)
lm = np.zeros(n); le = np.zeros(n); anc = {L: np.zeros(n) for L in (24, 36, 48, 60)}; cv = np.zeros(n); age = np.zeros(n)
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    s = df.loc[idx, "s"].values; h = df.loc[idx, "h"].values; t = df.loc[idx, "t"].values
    lm[idx] = np.log(MA.multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    le[idx] = np.log(MA.ev_multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    Yf, known = _filled(p, T); si = seasonal_index(p, T); act = p.active[:, :T + 1]
    for L in anc:
        lo = max(0, T - L + 1)
        a = act[:, lo:T + 1]
        mean = (Yf[:, lo:T + 1] * a).sum(1) / np.maximum(a.sum(1), 1)
        des = (si[:, p.month_num[lo:T + 1] - 1] * a).sum(1) / np.maximum(a.sum(1), 1)
        anc[L][idx] = mean[s] * si[s, p.month_num[t] - 1] / np.maximum(des[s], 0.2)
    st = fb.origin_state(T)
    cv[idx] = (st["std12"] / np.maximum(st["scale"], 0.5))[s]
    age[idx] = (T - p.first)[s]
codes = pd.factorize(df.Origin.astype(str) + "|" + df.s.astype(str))[0]
def ratio(f, a):
    sf = np.bincount(codes, f); sa = np.bincount(codes, a)
    return np.clip(np.where(sf > 0, sa / np.maximum(sf, 1e-9), 1.0), 0.3, 3)[codes]
ens = B.nested(df, members, "all", "lofo").values
A = df.actual.values
for se in [0.5, 0.75, 1.0]:
    f0 = ens * np.exp(0.5 * lm + se * le)
    for L in anc:
        r = ratio(f0, anc[L])
        print("ev", se, "win", L, " ".join(f"w{w}:{wape(A, f0 * r ** w):.4f}" for w in [0.15, 0.2, 0.25, 0.3]))
# segment-dependent weight (cv tercile x age bucket), nested LOFO
f0 = ens * np.exp(0.5 * lm + 1.0 * le)
r = ratio(f0, anc[48])
cvb = pd.qcut(cv, 3, labels=False)
ageb = np.digitize(age, [24, 48])
seg = cvb * 3 + ageb
W = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
out = np.zeros(n)
for o in sorted(df.Origin.unique()):
    te = (df.Origin == o).values; tr = ~te
    for g in np.unique(seg):
        m_tr = tr & (seg == g); m_te = te & (seg == g)
        wbest = min(W, key=lambda w: np.abs(A[m_tr] - f0[m_tr] * r[m_tr] ** w).sum())
        out[m_te] = f0[m_te] * r[m_te] ** wbest
print("segment-weight anchor (cv x age, LOFO):", B.report(df, out, "seg"))
full = {g: min(W, key=lambda w: np.abs(A[seg == g] - f0[seg == g] * r[seg == g] ** w).sum()) for g in np.unique(seg)}
print("full-data weights by (cv tercile, age bucket):", {(g // 3, g % 3): w for g, w in full.items()})
