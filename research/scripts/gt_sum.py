"""Summary of cached gt runs vs gbm_v2 on the same origins.  usage: python -P scratch/gt_sum.py SPEC1,SPEC2 [ORIGINS]"""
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
ref = ref[ref.Origin.isin(origins)].rename(columns={"pred": "gbm_v2"})
base = ref
for n in names:
    fs = [CACHE / f"{n}@{o}.parquet" for o in origins]
    if not all(f.exists() for f in fs):
        print("missing", n); continue
    r = pd.concat([pd.read_parquet(f) for f in fs]).rename(columns={"pred": n})
    base = base.merge(r[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
base = attach_attributes(p, base)
rows = {}
for m in ["gbm_v2"] + [n for n in names if n in base.columns]:
    r = {"WAPE": wape(base.actual, base[m]), "Bias": bias(base.actual, base[m])}
    for o, g in base.groupby("Origin"):
        r[o] = wape(g.actual, g[m])
    agg = base.groupby(["Origin", "Date", "Product_Family"])[["actual", m]].sum()
    r["fam_month"] = wape(agg.actual, agg[m])
    r["d_vs_v2"] = r["WAPE"] - wape(base.actual, base["gbm_v2"])
    rows[m] = r
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).T.round(4).to_string())
