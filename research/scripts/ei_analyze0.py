import time
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, compare, wape, bias
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
t0 = time.time()
p = get_panel()
print("panel", time.time()-t0)
names = ["gbm_v2", "gbm_v1", "structural", "naive_seasonal", "seasonal_ma", "ets_damped", "tsb", "launch"]
df = load_preds(names, p)
print(len(df), df.Origin.value_counts().sort_index().to_dict())
print(compare(df, names).round(4).to_string())
print(df.Intermittency_Class.value_counts())
# simple blends
for w in [0.0, 0.1, 0.2, 0.3]:
    for other in ["structural", "naive_seasonal", "ets_damped", "gbm_v1"]:
        f = (1-w)*df.gbm_v2 + w*df[other]
        print(f"blend gbm_v2 + {w} {other}: WAPE {wape(df.actual, f):.4f} bias {bias(df.actual, f):+.4f}")
# zero actual analysis
z = df.actual == 0
ae = (df.actual - df.gbm_v2).abs()
print("rows zero share", z.mean(), "abs err share at zeros", ae[z].sum()/ae.sum(), "mean pred at zeros", df.gbm_v2[z].mean())
print("WAPE if zeros perfect", wape(df.actual, df.gbm_v2.where(~z, 0)))
# by horizon
print(df.groupby("h").apply(lambda g: wape(g.actual, g.gbm_v2)).round(3).to_dict())
