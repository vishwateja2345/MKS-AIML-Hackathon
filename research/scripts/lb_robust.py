"""Robustness of the linear nested correction: leave-one-feature-out, ridge, clip, family-month and per-fold numbers."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
from lb_nested import nested, report, D, EVAL, LV

ev = D[D["T"].isin(EVAL)]
report("base", ev.F.values, ev)
BEST = ["lm", "evr", "icer", "gg", "gmr"]
pr, e, betas = nested(BEST, ridge=1e-3, verbose=True)
report("nested BEST", pr, e)
for drop in BEST:
    f = [x for x in BEST if x != drop]
    pr, e, _ = nested(f, ridge=1e-3)
    report(f"  drop {drop}", pr, e)
for ridge in [0, 3e-4, 3e-3, 1e-2]:
    pr, e, _ = nested(BEST, ridge=ridge)
    report(f"  ridge {ridge}", pr, e)
for clip in [(0.7, 1.4), (0.8, 1.25), (0.9, 1.1)]:
    pr, e, _ = nested(BEST, ridge=1e-3, clip=clip)
    report(f"  clip {clip}", pr, e)
# only origins >= 2022-06 in training (drop the earliest, when EV was tiny and history short)
for mt in [38, 41, 44]:
    pr, e, _ = nested(BEST, ridge=1e-3, min_train_T=mt)
    report(f"  min_train_T {mt}", pr, e)
# also add the old 'ev' (pre-scaled) and 'ice' and gg split
for extra in [["ice"], ["ev"], ["smr24"], ["gmom"]]:
    pr, e, _ = nested(BEST + extra, ridge=1e-3)
    report(f"  + {extra}", pr, e)
