"""Ideas (3)/(4): post-processing of saved gbm_v2 backtest preds with order-pattern / holiday-zero rules."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris.models.features import FeatureBuilder
pd.set_option("display.width", 250)
p = get_panel()
df = load_preds(["gbm_v2", "structural"], p)
fb = FeatureBuilder(p)
m = "gbm_v2"
df["mon"] = df.Date.str[5:].astype(int)
onp = np.zeros(len(df)); zbm = np.zeros(len(df)); share = np.zeros(len(df))
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]; st = fb.origin_state(T)
    g = df.loc[idx]
    onp[idx] = st["on_prob"][g.s.values, g.mon.values - 1]
    zbm[idx] = st["zero_by_month"][g.s.values, g.mon.values - 1]
    share[idx] = st["order_share"][g.s.values]
df["on_prob"] = onp; df["zbm"] = zbm; df["share"] = share
print("base", round(wape(df.actual, df[m]), 4))
# (4) zero where on_prob < thr; re-allocate the removed volume to the next predicted-on month of the same series
for thr in [0.1, 0.25, 0.4, 0.5]:
    f = df[m].values.copy()
    cut = df.on_prob.values < thr
    # simple: zero without re-allocation
    f0 = np.where(cut, 0, f)
    # re-allocate: per (Origin, s), removed volume spread proportionally over remaining months
    tmp = df[["Origin", "s"]].copy(); tmp["rem"] = np.where(cut, f, 0); tmp["keep"] = f0
    gs = tmp.groupby(["Origin", "s"])[["rem", "keep"]].transform("sum")
    f1 = np.where(gs.keep.values > 0, f0 * (1 + gs.rem.values / np.maximum(gs.keep.values, 1e-9)), f)
    print(f"on_prob<{thr}: rows {cut.mean():.3f}  zero-only WAPE {wape(df.actual, f0):.4f}  realloc WAPE {wape(df.actual, f1):.4f}"
          f"  actual>0 share in cut rows {(df.actual.values[cut] > 0).mean():.3f}  pred mass cut {f[cut].sum() / f.sum():.4f}")
# (3) holiday zero months: series zero in this calendar month in most of the last 4 years
for thr in [0.5, 0.75, 0.99]:
    f = df[m].values.copy()
    cut = (df.zbm.values >= thr) & (df.share.values > 0.9)  # monthly-orderers with a recurring zero month
    f0 = np.where(cut, 0, f)
    print(f"holiday zbm>={thr} (monthly orderers): rows {cut.mean():.4f}  WAPE {wape(df.actual, f0):.4f}  actual>0 in cut {(df.actual.values[cut] > 0).mean():.3f}"
          f"  mean pred in cut {f[cut].mean():.2f} mean actual {df.actual.values[cut].mean():.2f}")
# which months have the zero-error mass
z = df.actual == 0
ae = (df.actual - df[m]).abs()
print("abs err at actual==0 share by month:", (ae[z].groupby(df.mon[z]).sum() / ae.sum()).round(4).to_dict())
# phantom: pred > 0.5*scale and actual 0
sc = df.groupby(["Origin", "s"])[m].transform("mean")
ph = z & (df[m] > 0.3 * sc)
print("phantom rows", ph.sum(), "err share", round(ae[ph].sum() / ae.sum(), 4), "on_prob dist", df.on_prob[ph].describe().round(2).to_dict())
mi = (~z) & (df[m] < 0.3 * sc)
print("missed rows", mi.sum(), "err share", round(ae[mi].sum() / ae.sum(), 4), "on_prob dist", df.on_prob[mi].describe().round(2).to_dict())
