import time
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, compare, wape, bias
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
p = get_panel()
df = load_preds(["gbm_v2", "structural"], p)
m = "gbm_v2"
print("base", wape(df.actual, df[m]))
# oracle rescaling at different groupings
for keys in [["Origin"], ["Origin", "Product_Family"], ["Origin", "Region"], ["Origin", "Product_Family", "Region"],
             ["Origin", "Customer_Name"], ["Origin", "SKU_ID"], ["Origin", "s"]]:
    g = df.groupby(keys)[["actual", m]].transform("sum")
    f = df[m] * (g.actual / g[m].replace(0, np.nan)).fillna(1)
    print("oracle rescale", keys, round(wape(df.actual, f), 4))
att = p.att
df["cyc"] = att.Ordering_Cycle.values[df.s]
df["cyc12"] = att.Cycle_Last_12m.values[df.s]
df["mon"] = df.Date.str[5:].astype(int)
df["age"] = df.t.values - df.h.values - p.first[df.s.values]
df["ae"] = (df.actual - df[m]).abs()
tot = df.ae.sum()
def summ(g):
    return pd.Series({"wape": wape(g.actual, g[m]), "bias": bias(g.actual, g[m]), "err_share": g.ae.sum() / tot,
                      "act_share": g.actual.sum() / df.actual.sum(), "n": len(g)})
print(df.groupby("cyc").apply(summ).round(4))
print(df.groupby("cyc12").apply(summ).round(4))
print(df.groupby("Region").apply(summ).round(4))
print(df.groupby("mon").apply(summ).round(4))
df["ageb"] = pd.cut(df.age, [-1, 6, 12, 24, 36, 60, 999])
print(df.groupby("ageb").apply(summ).round(4))
# zero actual vs pred
z = df.actual == 0
print("zero actual rows:", z.mean(), "err share", df.ae[z].sum() / tot)
lowp = df[m] < 0.2 * df.groupby(["Origin", "s"])[m].transform("mean")
print("pred near zero rows:", lowp.mean(), "err share", df.ae[lowp].sum() / tot, " actual>0 among them", (df.actual[lowp] > 0).mean())
# EU august / NA july
for reg, mo in [("Europe", 8), ("North America", 7), ("Europe", 9), ("North America", 8)]:
    g = df[(df.Region == reg) & (df.mon == mo)]
    print(reg, mo, summ(g).round(4).to_dict(), " zero actual share", (g.actual == 0).mean(), "pred<1 share", (g[m] < 1).mean())
