"""Evaluate lb_level group corrections on cached base GBM forecasts (5 folds)."""
import sys, time, warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
from celeris.panel import get_panel
from celeris import config as C
from celeris.backtest import eval_frame, wape, bias, attach_attributes
from celeris.models import lb_gbm, lb_level as LV

p = get_panel()
H = C.HORIZON
ORIG = C.BACKTEST_ORIGINS
BASE = {o: lb_gbm.base_forecast(p, p.mpos[o], H) for o in ORIG}
FR = {o: eval_frame(p, p.mpos[o]) for o in ORIG}
for o in ORIG:
    FR[o]["Origin"] = o
ALL = attach_attributes(p, pd.concat([FR[o] for o in ORIG], ignore_index=True))


def score(mults, label, show=True):
    preds = []
    for o in ORIG:
        f = FR[o]
        F = BASE[o] * (mults[o] if mults is not None else 1.0)
        preds.append(np.clip(F[f.s.values, f.h.values - 1], 0, None))
    pr = np.concatenate(preds)
    A = ALL.actual.values
    agg = ALL.assign(f=pr).groupby(["Origin", "Date", "Product_Family"])[["actual", "f"]].sum()
    pf = [wape(A[ALL.Origin.values == o], pr[ALL.Origin.values == o]) for o in ORIG]
    r = dict(label=label, WAPE=wape(A, pr), bias=bias(A, pr), fam_month=wape(agg.actual, agg.f), **{o: v for o, v in zip(ORIG, pf)})
    if show:
        print(f"{label:60s} WAPE {r['WAPE']:.4f} bias {r['bias']:+.4f} fam-month {r['fam_month']:.4f} folds {[round(v, 4) for v in pf]}", flush=True)
    return r


if __name__ == "__main__":
    t0 = time.time()
    score(None, "base")
    rows = []
    for kind, w, smooth, anchor, cand, two in [
        ("fampt", 0.5, 0, "raw", "core", False), ("fampt", 0.5, 3, "raw", "core", False),
        ("fampt", 0.5, -1, "raw", "core", False), ("fampt", 0.5, 0, "smooth", "core", False),
        ("fampt", 0.5, 3, "smooth", "core", False), ("fampt", 1.0, 3, "smooth", "core", False),
        ("fampt", 0.5, 3, "smooth", "all", False), ("fampt", 0.5, 3, "smooth", "core", True),
        ("fam", 0.5, 3, "smooth", "core", False), ("famptreg", 0.5, 3, "smooth", "core", False),
    ]:
        cands = LV.CORE if cand == "core" else LV.CANDIDATES
        mults = {o: LV.multipliers(p, p.mpos[o], H, BASE[o], kind=kind, w=w, smooth=smooth, anchor=anchor,
                                   candidates=cands, two=two) for o in ORIG}
        rows.append(score(mults, f"{kind} w={w} sm={smooth} anc={anchor} cand={cand} two={two}"))
    print(f"{time.time() - t0:.0f}s")
