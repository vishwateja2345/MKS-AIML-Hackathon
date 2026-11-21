"""How much gbm_v2 error comes from 'hedged' predictions (a fraction of an order) on cyclic series?"""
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
df["mon"] = df.Date.str[5:].astype(int)
cols = {k: np.zeros(len(df)) for k in ["on_prob", "share", "scale", "gap"]}
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]; st = fb.origin_state(T)
    g = df.loc[idx]
    cols["on_prob"][idx] = st["on_prob"][g.s.values, g.mon.values - 1]
    cols["share"][idx] = st["order_share"][g.s.values]
    cols["scale"][idx] = st["scale"][g.s.values]
    cols["gap"][idx] = st["gap"][g.s.values]
for k, v in cols.items():
    df[k] = v
df["osize"] = df.scale / np.maximum(df.share, 0.2)      # expected order size
df["r"] = df[m] / df.osize
df["ra"] = df.actual / df.osize
df["ae"] = (df.actual - df[m]).abs()
tot = df.ae.sum()
cyc = df.share < 0.75
print("cyclic rows (order_share<0.75):", cyc.mean().round(3), "err share", (df.ae[cyc].sum() / tot).round(3), "WAPE", round(wape(df.actual[cyc], df[m][cyc]), 4))
g = df[cyc]
bins = [-0.01, 0.05, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5, 99]
g = g.assign(rb=pd.cut(g.r, bins))
print(g.groupby("rb").apply(lambda x: pd.Series({"n": len(x), "err_share": x.ae.sum() / tot, "act0": (x.actual == 0).mean(),
                                                  "mean_ra": x.ra.mean(), "wape": wape(x.actual, x[m])})).round(4))
# median-rule what-if on hedged rows: if r in (0.2,0.8): choose 0 or osize*1.0 whichever closer to... (oracle on p)
print("on_prob distribution among cyclic rows:", pd.cut(g.on_prob, [-0.01, 0.01, 0.34, 0.5, 0.67, 0.99, 1]).value_counts().sort_index().to_dict())
# Non-cyclic: same table
g2 = df[~cyc].assign(rb=pd.cut(df[~cyc].r, bins))
print(g2.groupby("rb").apply(lambda x: pd.Series({"n": len(x), "err_share": x.ae.sum() / tot, "act0": (x.actual == 0).mean(),
                                                   "mean_ra": x.ra.mean(), "wape": wape(x.actual, x[m])})).round(4))
