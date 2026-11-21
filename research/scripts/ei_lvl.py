"""Is the per-SKU / per-series level error of gbm_v2 predictable from info at T?"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.backtest import load_preds, wape, bias
from celeris.models.ei_features import FeatureBuilder
pd.set_option("display.width", 250)
p = get_panel()
df = load_preds(["gbm_v2"], p)
fb = FeatureBuilder(p)
m = "gbm_v2"
rows = []
for o, g in df.groupby("Origin"):
    T = p.mpos[o]; st = fb.origin_state(T)
    Yf = st["Yf"]
    a = g.groupby("s")[["actual", m]].sum()
    s = a.index.values
    sku = p.keys.SKU_ID.values[s]
    r = pd.DataFrame({"Origin": o, "s": s, "sku": sku, "act": a.actual.values, "pred": a[m].values,
                      "pt": p.att.Powertrain_Application.values[s], "fam": p.family[s], "reg": p.region[s],
                      "age": T - p.first[s], "yoy": st["yoy"][s], "trend6": st["trend6"][s],
                      "mean12": st["mean12"][s], "scale": st["scale"][s]})
    # SKU-level pooled yoy across regions
    s12 = Yf[:, T - 11:T + 1].sum(1); p12 = Yf[:, T - 23:T - 11].sum(1)
    sk = pd.DataFrame({"sku": p.keys.SKU_ID.values, "s12": s12, "p12": p12}).groupby("sku").sum()
    r["sku_yoy"] = ((sk.s12 + 1) / (sk.p12 + 1)).reindex(sku).values
    rows.append(r)
R = pd.concat(rows, ignore_index=True)
R["ratio"] = R.act / R.pred.clip(lower=1)
R["lr"] = np.log((R.act + 1) / (R.pred + 1))
print("series-level log-ratio sd", R.lr.std().round(3))
print(R.groupby("pt").apply(lambda x: pd.Series({"n": len(x), "agg_ratio": x.act.sum() / x.pred.sum(), "med_lr": x.lr.median()})).round(3))
print(R.groupby(["Origin", "pt"]).apply(lambda x: x.act.sum() / x.pred.sum()).unstack().round(3))
R["ageb"] = pd.cut(R.age, [-1, 12, 24, 36, 60, 999])
print(R.groupby("ageb").apply(lambda x: pd.Series({"n": len(x), "agg_ratio": x.act.sum() / x.pred.sum(), "med_lr": x.lr.median()})).round(3))
R["yb"] = pd.qcut(R.yoy, 8, duplicates="drop")
print(R.groupby("yb").apply(lambda x: pd.Series({"n": len(x), "agg_ratio": x.act.sum() / x.pred.sum(), "med_lr": x.lr.median()})).round(3))
R["syb"] = pd.qcut(R.sku_yoy, 8, duplicates="drop")
print(R.groupby("syb").apply(lambda x: pd.Series({"n": len(x), "agg_ratio": x.act.sum() / x.pred.sum(), "med_lr": x.lr.median()})).round(3))
# sku-level component of the series log ratio
R["sku_lr"] = R.groupby(["Origin", "sku"]).lr.transform("mean")
R["nreg"] = R.groupby(["Origin", "sku"]).lr.transform("size")
mm = R[R.nreg >= 4]
print("var lr", mm.lr.var().round(4), "var sku component", mm.sku_lr.var().round(4), " (noise-only expectation ~ var/nreg)", (mm.lr.var() / mm.nreg.mean()).round(4))
# correlation of sku component with fold
print(R.groupby(["Origin", "fam"]).apply(lambda x: x.act.sum() / x.pred.sum()).unstack().round(3))
