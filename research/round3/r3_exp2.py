"""Round 3, experiment set 2: extra level-anchor signals (other windows) added to the production correction, nested."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_nested import *  # noqa: E402,F401

from celeris.panel import get_panel  # noqa: E402

OUT = open(CACHE / "exp2.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)
    print(*a, flush=True)


p = get_panel()
cal = load_cal()
FE = list(K.FEATURES)
H = 19
SPECS = {"l12": ("flat", 12, 9), "l36": ("flat", 36, 24), "l60": ("flat", 60, 36), "l84": ("flat", 84, 48),
         "ew48": ("ew", dict(hl=48, window=96, min_months=24), None), "ew9": ("ew", dict(hl=9, window=36, min_months=9), None)}
new = {k: np.zeros(len(cal)) for k in SPECS}
t0 = time.time()
for T, idx in cal.groupby("T").groups.items():
    T = int(T)
    pos = cal.index.get_indexer(idx)
    rows = cal.iloc[pos]
    s, h = rows.s.values, rows.h.values - 1
    F = np.zeros((p.S, H))
    F[s, h] = rows.base.values
    mask = np.zeros((p.S, H), dtype=bool)
    mask[s, h] = True
    SI = K._season(p, T)[:, K._target_months(p, T, H) - 1]
    sF = np.where(mask, F, 0.0).sum(1)
    sSI = np.where(mask, SI, 0.0).sum(1)
    helios = K.helios_at(p, T)
    for name, (kind, a, b) in SPECS.items():
        if kind == "flat":
            lvl, n = K.trailing_level(p, T, a)
            ok = (n >= b)
        else:
            lvl, n = K.ew_level(p, T, **a)
            ok = np.isfinite(lvl)
        sA = np.nan_to_num(lvl) * sSI
        ok = ok & (sF > 0) & (sA > 0) & ~helios
        z = np.where(ok, K._log_ratio(sA, sF), 0.0)
        new[name][pos] = z[s]
for k, v in new.items():
    cal[k] = v
P(f"extra signals built in {time.time() - t0:.0f}s")
cal.to_parquet(CACHE / "cal2.parquet", index=False)


def timed(name, cols, **kw):
    t1 = time.time()
    r = run_nested(cal, make_Z=lambda d: d[cols].values, **kw)
    P(line(name, r) + f"   ({time.time() - t1:.0f}s)")
    return r


timed("E0 production", FE)
for k in SPECS:
    timed(f"+ {k}", FE + [k])
timed("+ l36 + l60", FE + ["l36", "l60"])
timed("+ l60 + l84", FE + ["l60", "l84"])
timed("+ l12 + l36 + l60 + l84", FE + ["l12", "l36", "l60", "l84"])
timed("+ ew9 + ew48", FE + ["ew9", "ew48"])
timed("+ all six new", FE + list(SPECS))
timed("replace anc,l24 by l12,l36,l60,l84", [c for c in FE if c not in ("anc", "l24")] + ["l12", "l36", "l60", "l84"])
OUT.close()
