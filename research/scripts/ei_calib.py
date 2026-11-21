"""Segment-wise multiplicative calibration of gbm_v2 (mean -> median), chosen on other folds (LOFO) / earlier folds."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris.models.ei_features import FeatureBuilder
pd.set_option("display.width", 250)
p = get_panel()
df = load_preds(["gbm_v2"], p)
fb = FeatureBuilder(p)
m = "gbm_v2"
sc = np.zeros(len(df)); cv = np.zeros(len(df)); share = np.zeros(len(df))
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]; st = fb.origin_state(T)
    s = df.loc[idx, "s"].values
    sc[idx] = st["scale"][s]; cv[idx] = st["std12"][s] / np.maximum(st["scale"][s], 0.5); share[idx] = st["order_share"][s]
df["scale"] = sc; df["cv"] = cv; df["share"] = share
df["age"] = (df.t - df.h) - p.first[df.s.values]
df["sb"] = pd.qcut(df.scale, 6, labels=False, duplicates="drop")
df["cvb"] = pd.qcut(df.cv, 5, labels=False, duplicates="drop")
df["hb"] = pd.cut(df.h, [0, 6, 12, 19], labels=False)
df["ab"] = pd.cut(df.age, [-1, 12, 24, 48, 999], labels=False)
df["r"] = df.actual / df[m].clip(lower=1e-6)
origins = sorted(df.Origin.unique())
ks = np.linspace(0.8, 1.2, 41)


def best_k(g):
    a, f = g.actual.values, g[m].values
    errs = [np.abs(a - k * f).sum() for k in ks]
    return ks[int(np.argmin(errs))]


for seg in [["sb"], ["cvb"], ["hb"], ["ab"], ["Intermittency_Class"], ["sb", "cvb"], ["Intermittency_Class", "hb"], ["ab", "sb"]]:
    out_lofo = df[m].copy(); out_fwd = df[m].copy()
    for o in origins:
        tr = df[df.Origin != o]; te = df.Origin == o
        kk = tr.groupby(seg).apply(best_k)
        out_lofo[te] = df.loc[te, m] * df.loc[te, seg].merge(kk.rename("k"), left_on=seg, right_index=True, how="left").k.fillna(1).values
        trf = df[df.Origin < o]
        if len(trf):
            kk = trf.groupby(seg).apply(best_k)
            out_fwd[te] = df.loc[te, m] * df.loc[te, seg].merge(kk.rename("k"), left_on=seg, right_index=True, how="left").k.fillna(1).values
    per = [round(wape(g.actual, out_lofo[g.index]), 4) for _, g in df.groupby("Origin")]
    perf = [round(wape(g.actual, out_fwd[g.index]), 4) for _, g in df.groupby("Origin")]
    print(seg, "LOFO", round(wape(df.actual, out_lofo), 4), per, "| fwd", perf, "full-data k:", df.groupby(seg).apply(best_k).round(2).to_dict())
print("base per fold", [round(wape(g.actual, g[m]), 4) for _, g in df.groupby("Origin")])
