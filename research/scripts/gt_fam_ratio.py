# Family-level 19-month ratio pred/actual for gbm_v2 by fold (all 5 folds): is there a systematic pattern?
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.backtest import load_preds
res = load_preds(["gbm_v2"])
f = res.groupby(["Origin", "Product_Family"])[["actual", "gbm_v2"]].sum()
print((f.gbm_v2 / f.actual).unstack(0).round(3).to_string())
