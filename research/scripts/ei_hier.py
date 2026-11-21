"""Hierarchical level combination: rescale a bottom-up forecast so that its 19-month total per group (series / SKU /
family-region) moves toward a simple top-down level estimate of that group. Cheap test on saved predictions."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris.models.ei_features import _filled
from celeris.models.baselines import seasonal_index
pd.set_option("display.width", 250)
p = get_panel()
base = sys.argv[1] if len(sys.argv) > 1 else "gbm_v2"
df = load_preds([base], p)
m = base
sku = pd.factorize(p.att.SKU_ID)[0]
famreg = pd.factorize(p.att.Product_Family.astype(str) + "|" + p.att.Region.astype(str))[0]
# simple level estimate per series-target-month: m12 x region-family seasonal index / mean index of the last 12 months
est = {k: np.zeros(len(df)) for k in ["m12", "m24", "m12_sky", "m12_fry"]}
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]
    Yf, known = _filled(p, T)
    si = seasonal_index(p, T)
    act = p.active[:, :T + 1]
    def mean_act(lo):
        a = act[:, lo:T + 1]
        return (Yf[:, lo:T + 1] * a).sum(1) / np.maximum(a.sum(1), 1)
    m12, m24 = mean_act(T - 11), mean_act(T - 23)
    des = si[:, p.month_num[T - 11:T + 1] - 1].mean(1)
    # pooled growth: sku and famreg yoy (last 12 vs previous 12), eligible series only
    el = p.first <= T - 23
    L = np.where(el, Yf[:, T - 11:T + 1].sum(1), 0); P = np.where(el, Yf[:, T - 23:T - 11].sum(1), 0)
    sky = ((np.bincount(sku, L) + 1) / (np.bincount(sku, P) + 1))[sku]
    fry = ((np.bincount(famreg, L) + 1) / (np.bincount(famreg, P) + 1))[famreg]
    g = df.loc[idx]
    s, t = g.s.values, g.t.values
    sf = si[s, p.month_num[t] - 1] / np.maximum(des[s], 0.2)
    est["m12"][idx] = m12[s] * sf
    est["m24"][idx] = m24[s] * sf
    est["m12_sky"][idx] = m12[s] * sf * np.clip(sky[s], 0.6, 1.6) ** 0.5
    est["m12_fry"][idx] = m12[s] * sf * np.clip(fry[s], 0.6, 1.6) ** 0.5
for k, v in est.items():
    df[k] = v
df["sku"] = sku[df.s.values]; df["famreg"] = famreg[df.s.values]
print("base", round(wape(df.actual, df[m]), 4))
for grp in ["s", "sku", "famreg"]:
    for e in ["m12", "m24", "m12_sky", "m12_fry"]:
        gs = df.groupby(["Origin", grp])[[m, e]].transform("sum")
        ratio = (gs[e] / gs[m].replace(0, np.nan)).fillna(1).clip(0.3, 3)
        res = []
        for w in [0.1, 0.2, 0.3, 0.4]:
            f = df[m] * ratio ** w
            res.append(f"w={w}: {wape(df.actual, f):.4f}")
        print(grp, e, " | ".join(res))
