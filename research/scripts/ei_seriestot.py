"""Series-total (level) WAPE of members and of the ensemble; does the ensemble still over-react?"""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import wape
from celeris.models import ei_blend as B
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
df["ens"] = B.nested(df, members, "all", "lofo").values
for m in members + ["ens"]:
    a = df.groupby(["Origin", "s"])[["actual", m]].sum()
    print(f"{m:12s} WAPE {wape(df.actual, df[m]):.4f}  series-total WAPE {wape(a.actual, a[m]):.4f}")
