"""Nested exploration round 3: per-series mean reversion + the group terms."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
from lb_nested import nested, report, D, EVAL, LV

ev = D[D["T"].isin(EVAL)]
report("base", ev.F.values, ev)
for feats in [["smr"], ["smr24"], ["sl3"], ["sl6"]]:
    b, _ = LV.fit_beta(ev.A.values, ev.F.values, ev[feats].values, ridge=0)
    pr = ev.F.values * np.clip(np.exp(ev[feats].values @ b), 0.5, 2)
    report(f"IN-SAMPLE {'+'.join(feats)} b={np.round(b, 3)}", pr, ev)
G = ["lm", "ev", "ice", "gg"]
for extra in [[], ["smr"], ["smr24"], ["sl3"], ["smr", "sl3"], ["gmr"], ["gmr", "smr"], ["smr", "y12", "y24"]]:
    for kw in [dict(), dict(min_train_T=38), dict(decay=12, min_train_T=38)]:
        args = dict(ridge=1e-3); args.update(kw)
        pr, e, betas = nested(G + extra, **args)
        report(f"nested {'+'.join(G + extra)} {kw}", pr, e)
pr, e, betas = nested(G + ["smr", "gmr"], ridge=1e-3, min_train_T=38, verbose=True)
