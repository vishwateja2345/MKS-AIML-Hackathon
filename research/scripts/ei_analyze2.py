import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
p = get_panel()
df = load_preds(["gbm_v2"], p)
m = "gbm_v2"
for k in [0.94, 0.96, 0.98, 1.0, 1.02, 1.04, 1.06]:
    f = df[m] * k
    per = [round(wape(g.actual, g[m] * k), 4) for _, g in df.groupby("Origin")]
    print(f"k={k}: WAPE {wape(df.actual, f):.4f}  per fold {per}")
# Y vs Yu difference in eval rows
Y = p.Y[df.s.values, df.t.values]; Yu = p.Yu[df.s.values, df.t.values]
print("eval rows: share Y!=Yu", np.mean(np.abs(Y - Yu) > 0.5), " sum Yu/sum Y", np.nansum(Yu) / np.nansum(Y))
print("WAPE of perfect Y vs Yu", wape(Yu, np.nan_to_num(Y)))
# error type for cyclic series
cyc = p.att.Cycle_Last_12m.values[df.s]
for c in ["monthly", "bi-monthly", "quarterly"]:
    g = df[cyc == c]
    a, f = g.actual.values, g[m].values
    sc = g.groupby(["Origin", "s"])[m].transform("mean").values
    pz = f < 0.25 * sc
    az = a == 0
    tot = np.abs(a - f).sum()
    print(c, "rows", len(g), "missed orders (pred~0, act>0): err share", round(np.abs(a - f)[pz & ~az].sum() / tot, 3),
          "phantom (pred>0, act=0):", round(np.abs(a - f)[~pz & az].sum() / tot, 3),
          "size (both>0):", round(np.abs(a - f)[~pz & ~az].sum() / tot, 3), " both zero:", round(np.abs(a - f)[pz & az].sum() / tot, 3))
