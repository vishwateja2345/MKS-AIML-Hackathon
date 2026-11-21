"""Contribution of each post-processing step on top of the (LOFO) ensemble and on gbm_v2, fixed constants."""
import sys, warnings; warnings.filterwarnings("ignore")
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
df = B.library(members + ["gbm_v2"], p)
n = len(df)
lm = np.zeros(n); le = np.zeros(n); anc = np.zeros(n)
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    s = df.loc[idx, "s"].values; h = df.loc[idx, "h"].values; t = df.loc[idx, "t"].values
    lm[idx] = np.log(MA.multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    le[idx] = np.log(MA.ev_multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    Yf, known = _filled(p, T); si = seasonal_index(p, T); act = p.active[:, :T + 1]
    a = act[:, T - 35:T + 1]
    mean = (Yf[:, T - 35:T + 1] * a).sum(1) / np.maximum(a.sum(1), 1)
    des = si[:, p.month_num[T - 35:T + 1] - 1].mean(1)
    anc[idx] = mean[s] * si[s, p.month_num[t] - 1] / np.maximum(des[s], 0.2)
codes = pd.factorize(df.Origin.astype(str) + "|" + df.s.astype(str))[0]
def anchor(f, w):
    sf = np.bincount(codes, f); sa = np.bincount(codes, anc)
    r = np.clip(np.where(sf > 0, sa / np.maximum(sf, 1e-9), 1.0), 0.3, 3)[codes]
    return f * r ** w
ens = B.nested(df, members, "all", "lofo").values
rows = []
for bn, base in [("gbm_v2", df.gbm_v2.values), ("ens", ens)]:
    for sm, se, w in [(0, 0, 0), (0.5, 0, 0), (0, 0.25, 0), (0, 1, 0), (0, 0, 0.2), (0.5, 0.25, 0), (0.5, 1, 0), (0.5, 0, 0.2),
                      (0, 1, 0.2), (0.5, 0.25, 0.2), (0.5, 0.5, 0.2), (0.5, 1, 0.2), (0.5, 1, 0.3), (0.5, 0.75, 0.2)]:
        f = anchor(base * np.exp(sm * lm + se * le), w)
        rows.append(B.report(df, f, f"{bn} macro{sm} ev{se} anc{w}"))
print(pd.DataFrame(rows).set_index("name").round(4).to_string())
