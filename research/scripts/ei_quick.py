import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, compare, wape, bias
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
p = get_panel()
names = sys.argv[1].split(",")
df = load_preds(names, p)
print(compare(df, names).round(4).to_string())
base = names[0]
for o in names[1:]:
    for w in [0.2, 0.3, 0.5, 0.7]:
        f = (1 - w) * df[base] + w * df[o]
        per = [round(wape(g.actual, (1 - w) * g[base] + w * g[o]), 4) for _, g in df.groupby("Origin")]
        print(f"{base}+{w}*{o}: WAPE {wape(df.actual, f):.4f} bias {bias(df.actual, f):+.4f} {per}")
