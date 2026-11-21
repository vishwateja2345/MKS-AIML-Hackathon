"""Breakdown of cached gt runs by powertrain / age / horizon vs gbm_v2.  usage: gt_cmp.py SPEC1,SPEC2 [ORIGINS]"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris import config as C
from celeris.panel import get_panel
from celeris.backtest import attach_attributes, wape, bias
CACHE = Path(__file__).resolve().parent / "gt_cache"
names = sys.argv[1].split(",")
o_arg = sys.argv[2] if len(sys.argv) > 2 else "2f"
origins = C.BACKTEST_ORIGINS if o_arg == "all" else (["2024-03", "2025-03"] if o_arg == "2f" else o_arg.split(","))
p = get_panel()
ref = pd.read_parquet(C.BACKTEST_DIR / "preds_gbm_v2.parquet")
base = ref[ref.Origin.isin(origins)].rename(columns={"pred": "gbm_v2"})
for n in names:
    r = pd.concat([pd.read_parquet(CACHE / f"{n}@{o}.parquet") for o in origins]).rename(columns={"pred": n})
    base = base.merge(r[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
base = attach_attributes(p, base)
base["age"] = base.Origin.map(p.mpos).values - p.first[base.s.values]
base["ageb"] = pd.cut(base.age, [-1, 12, 24, 48, 999]).astype(str)
base["hb"] = pd.cut(base.h, [0, 6, 12, 19]).astype(str)
ms = ["gbm_v2"] + names
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
for key in [["Origin", "Powertrain_Application"], ["ageb"], ["hb"], ["Region"]]:
    rows = []
    for k, g in base.groupby(key):
        r = {"key": k}
        for m in ms:
            r[m + "_W"] = wape(g.actual, g[m]); r[m + "_B"] = bias(g.actual, g[m])
        rows.append(r)
    print(pd.DataFrame(rows).set_index("key").round(3).to_string())
