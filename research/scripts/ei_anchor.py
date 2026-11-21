"""Where does the level anchor help? Segment breakdown + age-gated / robust anchor variants (fixed constants)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape, bias
from celeris.models import ei_blend as B
from celeris.models import macro_adjust as MA
from celeris.models.ei_features import _filled
from celeris.models.baselines import seasonal_index
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
n = len(df)
lm = np.zeros(n); le = np.zeros(n); A = {k: np.zeros(n) for k in ["m36", "med36", "m24", "m48"]}
age = np.zeros(n)
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    s = df.loc[idx, "s"].values; h = df.loc[idx, "h"].values; t = df.loc[idx, "t"].values
    lm[idx] = np.log(MA.multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    le[idx] = np.log(MA.ev_multipliers(p, T, 19, shrink=1.0)[s, h - 1])
    Yf, known = _filled(p, T)
    si = seasonal_index(p, T)
    act = p.active[:, :T + 1]
    for k, L in [("m36", 36), ("m24", 24), ("m48", 48)]:
        a = act[:, T - L + 1:T + 1]
        mean = (Yf[:, T - L + 1:T + 1] * a).sum(1) / np.maximum(a.sum(1), 1)
        des = si[:, p.month_num[T - L + 1:T + 1] - 1].mean(1)
        A[k][idx] = mean[s] * si[s, p.month_num[t] - 1] / np.maximum(des[s], 0.2)
    # robust: median of 12-month rolling means over the last 36 months
    cs = np.cumsum(np.concatenate([np.zeros((p.S, 1)), Yf], 1), 1)
    roll = np.stack([(cs[:, e + 1] - cs[:, e - 11]) / 12 for e in range(T - 24, T + 1)], 1)
    med = np.median(roll, 1)
    des12 = si[:, p.month_num[T - 11:T + 1] - 1].mean(1)
    A["med36"][idx] = med[s] * si[s, p.month_num[t] - 1] / np.maximum(des12[s], 0.2)
    age[idx] = T - p.first[s]
codes = pd.factorize(df.Origin.astype(str) + "|" + df.s.astype(str))[0]
ens = B.nested(df, members, "all", "lofo").values
f0 = ens * np.exp(0.5 * lm + 1.0 * le)
def ratio(f, anchor):
    sf = np.bincount(codes, f); sa = np.bincount(codes, anchor)
    return np.clip(np.where(sf > 0, sa / np.maximum(sf, 1e-9), 1.0), 0.3, 3)[codes]
print("f0 (macro .5, ev 1)", B.report(df, f0, "f0"))
for an in A:
    r = ratio(f0, A[an])
    for wl in [0.1, 0.2, 0.3]:
        f = f0 * r ** wl
        print(an, wl, round(wape(df.actual, f), 4), [round(wape(g.actual, f[g.index]), 4) for _, g in df.groupby("Origin")])
r = ratio(f0, A["m36"])
f = f0 * r ** 0.2
df["f0"] = f0; df["f"] = f; df["age"] = age
df["ageb"] = pd.cut(df.age, [-1, 12, 24, 36, 60, 999]).astype(str)
df["pt"] = p.att.Powertrain_Application.values[df.s.values]
for seg in ["ageb", "pt", "Intermittency_Class", "Region"]:
    print(df.groupby(seg).apply(lambda g: pd.Series({"n": len(g), "w_f0": wape(g.actual, g.f0), "w_f": wape(g.actual, g.f),
                                                     "b_f0": bias(g.actual, g.f0), "b_f": bias(g.actual, g.f)})).round(4))
# age-gated anchor: weight 0 for age < 36
for gate in [24, 36]:
    wl = np.where(age >= gate, 0.2, 0.0)
    f = f0 * r ** wl
    print("gate", gate, round(wape(df.actual, f), 4))
