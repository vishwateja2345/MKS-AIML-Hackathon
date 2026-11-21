"""Nested exploration round 4: raw EV path features with learned coefficients."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
from lb_nested import nested, report, D, EVAL, LV

ev = D[D["T"].isin(EVAL)]
report("base", ev.F.values, ev)
for feats in [["evr"], ["icer"], ["evr_h"], ["ev2"], ["lm_h"]]:
    b, _ = LV.fit_beta(ev.A.values, ev.F.values, ev[feats].values, ridge=0)
    pr = ev.F.values * np.clip(np.exp(ev[feats].values @ b), 0.5, 2)
    report(f"IN-SAMPLE {'+'.join(feats)} b={np.round(b, 3)}", pr, ev)
for feats in [["lm", "ev", "ice", "gg"], ["lm", "evr", "icer", "gg"], ["lm", "ev2", "ice", "gg"], ["lm", "evr", "evr_h", "icer", "gg"],
              ["lm", "lm_h", "evr", "icer", "gg"], ["lm", "evr", "icer", "gg", "gmr"], ["lm", "evr", "icer", "gg", "smr24"]]:
    for kw in [dict(), dict(min_train_T=38), dict(min_train_T=41)]:
        args = dict(ridge=1e-3); args.update(kw)
        pr, e, betas = nested(feats, **args)
        report(f"nested {'+'.join(feats)} {kw}", pr, e)
pr, e, betas = nested(["lm", "evr", "icer", "gg"], ridge=1e-3, verbose=True)
