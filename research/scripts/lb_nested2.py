"""Nested exploration of extended correction features (leakage-free)."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
from lb_nested import nested, report, D, EVAL, LV

ev = D[D["T"].isin(EVAL)]
report("base", ev.F.values, ev)
print("---- in-sample single features (upper bound)")
for feats in [["lm0"], ["gg_ev"], ["gg_ice"], ["gg_uni"], ["gg_h"], ["gmom"], ["gmr"], ["y24"]]:
    b, _ = LV.fit_beta(ev.A.values, ev.F.values, ev[feats].values, ridge=0)
    pr = ev.F.values * np.clip(np.exp(ev[feats].values @ b), 0.5, 2)
    report(f"IN-SAMPLE {'+'.join(feats)} b={np.round(b, 3)}", pr, ev)
print("---- nested")
cfgs = [
    ["lm", "ev", "ice", "gg"],
    ["lm0", "ev", "ice", "gg"],
    ["lm", "ev", "ice", "gg_ev", "gg_ice", "gg_uni"],
    ["lm", "ev", "ice", "gg_h"],
    ["lm", "ev", "ice", "gg", "gmom"],
    ["lm", "ev", "ice", "gg", "gmr"],
    ["lm", "ev", "ice", "gg", "ggs"],
    ["lm", "ev", "ice", "gg", "gmom", "gmr"],
    ["lm", "ev", "ice", "gg", "y12", "y24"],
]
for feats in cfgs:
    pr, e, betas = nested(feats, ridge=1e-3)
    report(f"nested {'+'.join(feats)}", pr, e)
print("---- training window variants for lm+ev+ice+gg")
for kw in [dict(max_lag=24), dict(max_lag=36), dict(decay=12), dict(decay=24), dict(min_train_T=38), dict(ridge=3e-4), dict(ridge=3e-3)]:
    args = dict(ridge=1e-3); args.update(kw)
    pr, e, betas = nested(["lm", "ev", "ice", "gg"], **args)
    report(f"nested lm+ev+ice+gg {kw}", pr, e)
pr, e, betas = nested(["lm", "ev", "ice", "gg"], ridge=1e-3, verbose=True)
