import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from celeris.backtest import load_preds, wape, bias
res = load_preds(["gbm_v2"])
res["ae"] = (res.actual - res.gbm_v2).abs()
tot = res.groupby("Origin").ae.sum()
out = res.groupby(["Origin", "Powertrain_Application"]).apply(lambda g: pd.Series({"wape": wape(g.actual, g.gbm_v2), "bias": bias(g.actual, g.gbm_v2), "vol_share": g.actual.sum(), "err": g.ae.sum()}))
out["vol_share"] = out.vol_share / out.groupby(level=0).vol_share.transform("sum")
out["err_share"] = out.err / out.groupby(level=0).err.transform("sum")
print(out.drop(columns="err").round(3).unstack(1).to_string())
