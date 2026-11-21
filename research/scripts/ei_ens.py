"""Nested ensemble selection over the saved library."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape
from celeris.models import ei_blend as B
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
p = get_panel()
members = sys.argv[1].split(",")
hows = sys.argv[2].split(",") if len(sys.argv) > 2 else ["all"]
df = B.library(members, p)
rows = [B.report(df, m, m) for m in members]
for how in hows:
    for shrink in ([0.0] if how == "all" else [0.0, 0.5]):
        for scheme in ["lofo", "fwd"]:
            f, ws = B.nested(df, members, how=how, scheme=scheme, shrink=shrink, return_weights=True,
                             prior={"gbm_v2": 1.0, **{m: 0.0 for m in members if m != "gbm_v2"}} if "gbm_v2" in members else None)
            rows.append(B.report(df, f.values, f"{scheme}:{how}:s{shrink}"))
            if how == "all":
                print(scheme, {o: {k: round(v, 2) for k, v in w["__global__"].items() if v > 0} for o, w in ws.items()})
full = B.select(df, members, "all")
print("full-data global weights:", {k: round(v, 3) for k, v in full["__global__"].items() if v > 0})
print(pd.DataFrame(rows).set_index("name").round(4).to_string())
