"""Round 3, experiment set 5: an intercept (global scale) in the nested correction, fitted with the production objective
(row WAPE + lam x family-month WAPE + lam x total-month WAPE), and a fixed uplift for comparison."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_nested import *  # noqa: E402,F401

OUT = open(CACHE / "exp5.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)
    print(*a, flush=True)


cal = load_cal()
FE = list(K.FEATURES)
cal["one"] = 1.0


def timed(name, cols, **kw):
    t1 = time.time()
    r = run_nested(cal, make_Z=lambda d: d[cols].values, verbose=kw.pop("verbose", False), **kw)
    P(line(name, r) + f"   ({time.time() - t1:.0f}s)")
    return r


timed("E0 production", FE)
timed("E5a + intercept (lam .25/.25)", FE + ["one"], verbose=True)
timed("E5b + intercept (lam .5/.5)", FE + ["one"], lam_fam=0.5, lam_tot=0.5)
timed("E5c + intercept (lam 1/1)", FE + ["one"], lam_fam=1.0, lam_tot=1.0)
timed("E5d + intercept (lam 0/0)", FE + ["one"], lam_fam=0.0, lam_tot=0.0)
# fixed uplift on top of the production correction: scale the corrected forecasts
res = run_nested(cal, make_Z=lambda d: d[FE].values)
r = res["preds"]
for k in (1.01, 1.02, 1.03):
    q = r.assign(pred=r.pred * k)
    s = summarize(q)
    P(line(f"production x {k:.2f}", s))
OUT.close()
