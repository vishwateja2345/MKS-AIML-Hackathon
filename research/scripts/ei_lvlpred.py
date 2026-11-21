"""Which level estimators (computable at T) best predict the series' next-19-month total?  (no model fitting)
Compares own-window means, SKU-pooled growth and top-down share estimators against gbm_v2's own total."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape
from celeris.models.ei_features import _filled
pd.set_option("display.width", 250)
p = get_panel()
df = load_preds(["gbm_v2"], p)
sku = pd.factorize(p.att.SKU_ID)[0]
rows = []
for o, g in df.groupby("Origin"):
    T = p.mpos[o]
    Yf, known = _filled(p, T)
    a = g.groupby("s").agg(act=("actual", "sum"), gbm=("gbm_v2", "sum"), n=("h", "size"), hs=("t", lambda x: tuple(x)))
    a = a[a.n == 19]
    s = a.index.values
    ok = (p.first[s] <= T - 35)
    a, s = a[ok], s[ok]
    # seasonal profile of the 19 target months vs. the 12 months before T, from the series' own 36 months
    def m(lo, hi):
        return Yf[:, max(lo, 0):hi + 1].mean(1)
    m12, m6, m3, m24, m36 = m(T - 11, T), m(T - 5, T), m(T - 2, T), m(T - 23, T), m(T - 35, T)
    p12 = m(T - 23, T - 12)
    yoy = (m12 + 0.1) / (p12 + 0.1)
    # same-months-last-year growth for last 6 months
    yoy6 = (Yf[:, T - 5:T + 1].sum(1) + 1) / (Yf[:, T - 17:T - 11].sum(1) + 1)
    # sku pooled
    S12 = np.bincount(sku, weights=Yf[:, T - 11:T + 1].sum(1)); P12 = np.bincount(sku, weights=Yf[:, T - 23:T - 11].sum(1))
    S6 = np.bincount(sku, weights=Yf[:, T - 5:T + 1].sum(1)); P6 = np.bincount(sku, weights=Yf[:, T - 17:T - 11].sum(1))
    sku_yoy = ((S12 + 1) / (P12 + 1))[sku]; sku_yoy6 = ((S6 + 1) / (P6 + 1))[sku]
    # seasonal factor: ratio of the target-month calendar mix to a 12-month average, from the series' own last 36 months
    mon = p.month_num
    own_si = np.ones((p.S, 12))
    blk = Yf[:, T - 35:T + 1]; mm = mon[T - 35:T + 1]
    mean36 = blk.mean(1)
    for k in range(1, 13):
        own_si[:, k - 1] = np.where(mean36 > 0, blk[:, mm == k].mean(1) / np.maximum(mean36, 1e-9), 1.0)
    tgt = np.arange(T + 1, T + 20)
    sf = own_si[:, mon[tgt] - 1].mean(1) / own_si[:, mon[T - 11:T + 1] - 1].mean(1)
    sf = np.clip(sf, 0.7, 1.3)
    r = pd.DataFrame({"Origin": o, "s": s, "act": a.act.values, "gbm": a.gbm.values})
    for name, lv in [("m12", m12), ("m6", m6), ("m3", m3), ("m24", m24), ("m36", m36),
                     ("m12*yoy^.5", m12 * np.clip(yoy, 0.5, 2) ** 0.5), ("m12*skuyoy^.5", m12 * np.clip(sku_yoy, 0.5, 2) ** 0.5),
                     ("m12*skuyoy", m12 * np.clip(sku_yoy, 0.5, 2)), ("m12*skuyoy6^.5", m12 * np.clip(sku_yoy6, 0.5, 2) ** 0.5),
                     ("m6*skuyoy6^0", m6), ("0.5m12+0.5m6", 0.5 * m12 + 0.5 * m6), ("m12*yoy6^.5", m12 * np.clip(yoy6, 0.5, 2) ** .5)]:
        r[name] = 19 * lv[s]
        r[name + "_sf"] = 19 * lv[s] * sf[s]
    rows.append(r)
R = pd.concat(rows, ignore_index=True)
print("series", len(R))
res = {}
for c in R.columns[4:]:
    res[c] = {"tot_wape": wape(R.act, R[c]), **{o: wape(g.act, g[c]) for o, g in R.groupby("Origin")}}
res["gbm"] = {"tot_wape": wape(R.act, R.gbm), **{o: wape(g.act, g.gbm) for o, g in R.groupby("Origin")}}
print(pd.DataFrame(res).T.sort_values("tot_wape").round(4).to_string())
# how much does a 50/50 blend of gbm total and best estimator help (total level)?
for c in ["m12*skuyoy6^.5_sf", "m12*skuyoy^.5_sf", "m12_sf", "0.5m12+0.5m6_sf"]:
    for w in [0.2, 0.4]:
        f = (1 - w) * R.gbm + w * R[c]
        print(c, w, round(wape(R.act, f), 4))
