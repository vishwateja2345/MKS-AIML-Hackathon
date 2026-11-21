"""Offline averages of cached gt runs (equivalent to averaging member models).
usage: gt_avg.py "A+B" "A+B+C" ... [--o 2f|all|list]"""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris import config as C
from celeris.panel import get_panel
from celeris.backtest import attach_attributes, wape, bias
CACHE = Path(__file__).resolve().parent / "gt_cache"
args = [a for a in sys.argv[1:] if not a.startswith("--o")]
o_arg = "2f"
for i, a in enumerate(sys.argv):
    if a == "--o":
        o_arg = sys.argv[i + 1]
args = [a for a in args if a != o_arg]
origins = C.BACKTEST_ORIGINS if o_arg == "all" else (["2024-03", "2025-03"] if o_arg == "2f" else o_arg.split(","))
p = get_panel()
names = sorted(set(sum([a.split("+") for a in args], [])))
ref = pd.read_parquet(C.BACKTEST_DIR / "preds_gbm_v2.parquet")
base = ref[ref.Origin.isin(origins)].rename(columns={"pred": "gbm_v2"})
for n in names:
    if n == "gbm_v2":
        continue
    r = pd.concat([pd.read_parquet(CACHE / f"{n}@{o}.parquet") for o in origins]).rename(columns={"pred": n})
    base = base.merge(r[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
base = attach_attributes(p, base)
rows = {}
for a in ["gbm_v2"] + names + [a for a in args if "+" in a]:
    f = base[a.split("+")].mean(1)
    r = {"WAPE": wape(base.actual, f), "Bias": bias(base.actual, f)}
    for o, g in base.assign(f=f).groupby("Origin"):
        r[o] = wape(g.actual, g.f)
    agg = base.assign(f=f).groupby(["Origin", "Date", "Product_Family"])[["actual", "f"]].sum()
    r["fam_month"] = wape(agg.actual, agg.f)
    rows[a] = r
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).T.round(4).to_string())
