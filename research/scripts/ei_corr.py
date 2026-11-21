"""Error correlation between library members (diversity check)."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models import ei_blend as B
pd.set_option("display.width", 250)
p = get_panel()
members = sys.argv[1].split(",")
df = B.library(members, p)
E = pd.DataFrame({m: df[m] - df.actual for m in members})
print(E.corr().round(3).to_string())
# pairwise 50/50 blend gain over the better one
from celeris.backtest import wape
rows = []
for i, a in enumerate(members):
    for b in members[i + 1:]:
        wa, wb = wape(df.actual, df[a]), wape(df.actual, df[b])
        w5 = wape(df.actual, 0.5 * df[a] + 0.5 * df[b])
        rows.append((a, b, round(wa, 4), round(wb, 4), round(w5, 4), round(w5 - min(wa, wb), 4)))
print(pd.DataFrame(rows, columns=["a", "b", "wa", "wb", "w50", "gain"]).sort_values("gain").head(15).to_string())
