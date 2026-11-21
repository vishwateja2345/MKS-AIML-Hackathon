"""Level-only blends: keep gbm_v2's monthly shape, move each series' horizon total toward another model's total."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
pd.set_option("display.width", 250)
p = get_panel()
others = ["structural", "naive_seasonal", "seasonal_ma", "ma12", "ets_damped", "tsb", "ei_tw", "ei_twlin"]
df = load_preds(["gbm_v2"] + others, p)
m = "gbm_v2"
print("base", round(wape(df.actual, df[m]), 4))
key = ["Origin", "s"]
for o in others:
    gs = df.groupby(key)[[m, o]].transform("sum")
    ratio = (gs[o] / gs[m].replace(0, np.nan)).fillna(1).clip(0.3, 3)
    res = []
    for w in [0.1, 0.2, 0.3, 0.5]:
        f = df[m] * (1 - w + w * ratio)
        per = [round(wape(g.actual, f[g.index]), 4) for _, g in df.groupby("Origin")]
        res.append(f"w={w}: {wape(df.actual, f):.4f} ({bias(df.actual, f):+.3f}) {per}")
    print(o, " | ".join(res[:2])); print("   ", " | ".join(res[2:]))
# shape-vs-level: gbm level with other's shape?
for o in ["structural", "naive_seasonal", "ei_twlin"]:
    gs = df.groupby(key)[[m, o]].transform("sum")
    f = df[o] * (gs[m] / gs[o].replace(0, np.nan)).fillna(0)
    print("level of gbm, shape of", o, round(wape(df.actual, f), 4))
