# Hydraulic / Powertrain / Precision over-forecast at 2025-03 under f_all: which powertrain and which features?
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris import config as C
from celeris.panel import get_panel
from celeris.backtest import attach_attributes, wape, bias
CACHE = Path("scratch/gt_cache")
p = get_panel()
o = "2025-03"
ref = pd.read_parquet(C.BACKTEST_DIR / "preds_gbm_v2.parquet")
b = ref[ref.Origin == o].rename(columns={"pred": "gbm_v2"})
for n in ["f_all", "base"]:
    r = pd.read_parquet(CACHE / f"{n}@{o}.parquet").rename(columns={"pred": n})
    b = b.merge(r[["s", "t", n]], on=["s", "t"])
b = attach_attributes(p, b)
g = b.groupby(["Product_Family", "Powertrain_Application"])[["actual", "gbm_v2", "base", "f_all"]].sum()
print((g[["gbm_v2", "base", "f_all"]].div(g.actual, axis=0)).round(3).assign(vol=g.actual.astype(int)).to_string())
