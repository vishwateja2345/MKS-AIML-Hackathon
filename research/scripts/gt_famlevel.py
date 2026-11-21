# Is the family-month regression of f_all a level problem? Compare 19-month family totals and series-total WAPE.
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris import config as C
from celeris.panel import get_panel
from celeris.backtest import attach_attributes, wape, bias
CACHE = Path(__file__).resolve().parent / "gt_cache"
p = get_panel()
origins = ["2024-03", "2025-03"]
names = ["base", "f_all"]
ref = pd.read_parquet(C.BACKTEST_DIR / "preds_gbm_v2.parquet")
base = ref[ref.Origin.isin(origins)].rename(columns={"pred": "gbm_v2"})
for n in names:
    r = pd.concat([pd.read_parquet(CACHE / f"{n}@{o}.parquet") for o in origins]).rename(columns={"pred": n})
    base = base.merge(r[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
base = attach_attributes(p, base)
ms = ["gbm_v2"] + names
s = base.groupby(["Origin", "s"])[["actual"] + ms].sum()
for m in ms:
    print(m, "series-total WAPE", round(wape(s.actual, s[m]), 4))
f = base.groupby(["Origin", "Product_Family"])[["actual"] + ms].sum()
print((f[ms].div(f.actual, axis=0)).round(3).to_string())
# family-month after removing family-level 19-month bias (shape only)
agg = base.groupby(["Origin", "Product_Family", "Date"])[["actual"] + ms].sum()
for m in ms:
    k = agg.groupby(level=[0, 1])[["actual", m]].transform("sum")
    adj = agg[m] * k.actual / k[m]
    print(m, "fam-month WAPE", round(wape(agg.actual, agg[m]), 4), " level-corrected (shape only)", round(wape(agg.actual, adj), 4))
