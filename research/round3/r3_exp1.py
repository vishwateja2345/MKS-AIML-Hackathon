"""Round 3, experiment set 1: cheap post-hoc variants of the nested correction (all strictly nested, 5 folds)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_nested import *  # noqa: E402,F401

OUT = open(CACHE / "exp1.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)
    print(*a, flush=True)


cal = load_cal()
FE = list(K.FEATURES)
P(f"calibration rows {len(cal):,}; backtest origins T={BT_T}")
base = lambda d: d[FE].values


def timed(name, **kw):
    t0 = time.time()
    r = run_nested(cal, **kw)
    P(line(name, r) + f"   ({time.time() - t0:.0f}s)")
    return r


r0 = timed("E0 production (6 signals)", make_Z=base)


def hb(d, edges):
    h = d.h.values
    out = []
    for lo, hi in edges:
        m = ((h >= lo) & (h <= hi)).astype(float)[:, None]
        out.append(d[FE].values * m)
    return np.hstack(out)


timed("E1a horizon buckets 1-9 / 10-19", make_Z=lambda d: hb(d, [(1, 9), (10, 19)]))
timed("E1b horizon buckets 1-6 / 7-12 / 13-19", make_Z=lambda d: hb(d, [(1, 6), (7, 12), (13, 19)]))
timed("E1c signals + signals x (h-10)/9", make_Z=lambda d: np.hstack([d[FE].values, d[FE].values * ((d.h.values - 10) / 9.0)[:, None]]))

fams = sorted(cal.fam.astype(str).unique())


def fam_lm(d):
    Z = d[FE].values.copy()
    lm = d["lm"].values
    cols = [np.where(d.fam.astype(str).values == f, lm, 0.0)[:, None] for f in fams]
    return np.hstack([Z[:, 1:]] + cols)


timed("E3a family-specific lm (7 coefficients)", make_Z=fam_lm)


def zero_int(d):
    Z = d[FE].values
    ir = (d.zero12.values > 0.3).astype(float)[:, None]
    return np.hstack([Z, Z[:, [3, 4]] * ir])


timed("E3c anc,l24 x intermittent (zero12>0.3)", make_Z=zero_int)


def size_int(d):
    Z = d[FE].values
    big = (d.base.values > 30).astype(float)[:, None]
    return np.hstack([Z, Z[:, [3, 4]] * big])


timed("E3d anc,l24 x large forecast (>30)", make_Z=size_int)

for hl in (12, 24, 48):
    timed(f"E21 recency weights half-life {hl} months", make_Z=base, recency_hl=hl)

timed("E22 aggregate penalties 0/0", make_Z=base, lam_fam=0.0, lam_tot=0.0)
timed("E22 aggregate penalties 0.5/0.5", make_Z=base, lam_fam=0.5, lam_tot=0.5)
OUT.close()
