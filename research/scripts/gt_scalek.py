import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from celeris.backtest import load_preds, wape
res = load_preds(["gbm_v2"])
for k in [0.92, 0.96, 1.0, 1.04, 1.08]:
    per = [round(wape(g.actual, k * g.gbm_v2), 4) for _, g in res.groupby("Origin")]
    print(k, round(wape(res.actual, k * res.gbm_v2), 4), per)
