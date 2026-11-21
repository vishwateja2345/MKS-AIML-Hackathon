"""Cheap two-part / median tests on saved gbm_v2 preds: snap hedged predictions of cyclic series to 0 or a full
order, and integer rounding (submission is integer)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris.models.ei_features import FeatureBuilder
p = get_panel()
df = load_preds(["gbm_v2"], p)
fb = FeatureBuilder(p)
m = "gbm_v2"
df["mon"] = df.Date.str[5:].astype(int)
onp = np.zeros(len(df)); share = np.zeros(len(df)); sc = np.zeros(len(df))
for o, idx in df.groupby("Origin").groups.items():
    T = p.mpos[o]; st = fb.origin_state(T); s = df.loc[idx, "s"].values
    onp[idx] = st["on_prob"][s, df.loc[idx, "mon"].values - 1]; share[idx] = st["order_share"][s]; sc[idx] = st["scale"][s]
f = df[m].values
a = df.actual.values
print("base", round(wape(a, f), 4))
# order size estimate per (Origin, s): mean prediction over months predicted 'on' (pred > 0.5 * max pred)
mx = df.groupby(["Origin", "s"])[m].transform("max").values
on = f > 0.5 * mx
osz = pd.Series(np.where(on, f, np.nan)).groupby([df.Origin.values, df.s.values]).transform("mean").values
cyc = share < 0.75
for thr in [0.3, 0.4, 0.5]:
    r = f / np.maximum(osz, 1e-9)
    g = f.copy()
    hedged = cyc & (r > 0.05) & (r < 0.8)
    g[hedged & (r < thr)] = 0
    g[hedged & (r >= thr)] = osz[hedged & (r >= thr)]
    print(f"snap thr={thr}: rows {hedged.mean():.4f} WAPE {wape(a, g):.4f} bias {bias(a, g):+.4f}")
for name, g in [("round", np.round(f)), ("floor", np.floor(f)), ("ceil", np.ceil(f)), ("round(f-0.2)", np.round(np.maximum(f - 0.2, 0)))]:
    print(name, round(wape(a, g), 5), "vs", round(wape(a, f), 5))
