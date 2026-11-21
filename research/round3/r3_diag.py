"""Round 3: residual diagnostics of the production backtest (ratio actual / final by segment), looking for systematic structure."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "diag.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


bt = pd.read_parquet(ROOT / "outputs" / "backtest" / "backtest_predictions.parquet")
P("columns:", list(bt.columns), "rows", len(bt))
col = "Final" if "Final" in bt.columns else "final"
bt["mon"] = bt.Date.str[5:].astype(int)
bt["yr"] = bt.Date.str[:4].astype(int)


def ratio_table(keys, min_share=0.005, by_origin=True, top=25):
    rows = []
    for k, g in bt.groupby(keys, observed=True):
        r = {"key": k if not isinstance(k, tuple) else "|".join(map(str, k)), "share": g.Actual.sum() / bt.Actual.sum(),
             "ratio": g.Actual.sum() / g[col].sum(), "wape": (g.Actual - g[col]).abs().sum() / g.Actual.sum()}
        if by_origin:
            for o, h in g.groupby("Origin"):
                r[o[2:]] = h.Actual.sum() / h[col].sum()
        rows.append(r)
    d = pd.DataFrame(rows)
    d = d[d.share >= min_share]
    d["dev"] = (d.ratio - 1).abs()
    return d.sort_values("dev", ascending=False).head(top).drop(columns="dev")


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
P("\n=== overall ratio actual/final:", bt.Actual.sum() / bt[col].sum())
P("\n=== by target calendar month")
P(ratio_table("mon", by_origin=True).round(3).to_string(index=False))
P("\n=== by region x calendar month (largest deviations)")
P(ratio_table(["Region", "mon"], 0.004, True, 20).round(3).to_string(index=False))
P("\n=== by family x calendar month (largest deviations)")
P(ratio_table(["Product_Family", "mon"], 0.004, True, 20).round(3).to_string(index=False))
bt["hb"] = pd.cut(bt.h, [0, 3, 6, 9, 12, 15, 19])
P("\n=== family x horizon bucket (largest deviations)")
P(ratio_table(["Product_Family", "hb"], 0.004, True, 15).round(3).to_string(index=False))
P("\n=== by Sales_Channel x Region")
P(ratio_table(["Sales_Channel", "Region"], 0.004, True, 12).round(3).to_string(index=False))
P("\n=== by Customer_Name x Region (largest deviations)")
P(ratio_table(["Customer_Name", "Region"], 0.003, True, 15).round(3).to_string(index=False))
P("\n=== by target calendar year x family (trend continuation)")
P(ratio_table(["yr", "Product_Family"], 0.003, True, 15).round(3).to_string(index=False))
out = bt
# zero share of the actual month and the forecast size
bt["fsz"] = pd.cut(bt[col], [-1, 0.5, 2, 5, 15, 40, 1e9])
P("\n=== by forecast size bucket")
P(ratio_table("fsz", 0.0001, True, 10).round(3).to_string(index=False))
P("\n=== actual zero vs forecast")
z = out[out.Actual == 0]
P(f"actual==0 rows share {len(z) / len(out):.3f}; mean forecast there {z[col].mean():.2f}; forecast units on zero rows {z[col].sum() / out[col].sum():.4f} of forecast total")
nz = out[out.Actual > 0]
P(f"forecast==0 rows share {(out[col] < 0.5).mean():.3f}; actual units on those rows {out[out[col] < 0.5].Actual.sum() / out.Actual.sum():.4f} of actual total")
OUT.close()
