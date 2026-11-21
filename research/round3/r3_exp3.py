"""Round 3, experiment set 3: series-specific trend extrapolation signals (OLS slope of the series' de-seasonalised level
relative to its fixed-composition family x region x powertrain group, over 36 to 84 months), added to the correction.

Signal at row (s, h):  clip(b_s x (h + 6), -0.5, 0.5),  b_s = per-month log slope  (h + 6: months from the centre of the
12-month level window the base forecast reacts to, to the target month).  Everything uses data <= T (celeris Panel.history)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_nested import *  # noqa: E402,F401

from celeris.panel import get_panel  # noqa: E402

OUT = open(CACHE / "exp3.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)
    print(*a, flush=True)


p = get_panel()
FE = list(K.FEATURES)
H = 19
BLOCK = 6


def slopes(p, T, nblocks, relative=True):
    """Per-month log slope of each series (NaN when fewer than 5 valid blocks)."""
    Yi, ok, known = K._hist(p, T)
    si = K._season(p, T)
    mon = p.month_num[:T + 1]
    Yd = Yi / np.maximum(si[:, mon - 1], 0.2)
    start = K._switch_start(p, T)
    S = p.S
    B = np.full((S, nblocks), np.nan)
    cols = np.arange(T + 1)
    for j in range(nblocks):
        hi = T - BLOCK * (nblocks - 1 - j)
        lo = hi - BLOCK + 1
        if lo < 0:
            continue
        v = known[:, lo:hi + 1].all(1) & (start <= lo)
        B[:, j] = np.where(v, Yd[:, lo:hi + 1].sum(1), np.nan)
    B = np.where(B > 0, B, np.nan)
    L = np.log(B)
    if relative:
        app = p.att.Powertrain_Application.astype(str).values
        key = pd.Series(p.family.astype(str) + "|" + p.region.astype(str) + "|" + app)
        gid = pd.factorize(key)[0]
        full = np.isfinite(L).all(1)                       # mature members define the group path
        LG = np.full((gid.max() + 1, nblocks), np.nan)
        for g in range(gid.max() + 1):
            m = (gid == g) & full
            if m.sum() >= 3:
                LG[g] = np.log(np.nansum(B[m], axis=0))
        L = L - LG[gid]
    j = np.arange(nblocks, dtype=float)
    ok = np.isfinite(L)
    n = ok.sum(1)
    jm = np.where(ok, j[None, :], 0).sum(1) / np.maximum(n, 1)
    lm = np.where(ok, L, 0).sum(1) / np.maximum(n, 1)
    sxx = (np.where(ok, (j[None, :] - jm[:, None]) ** 2, 0)).sum(1)
    sxy = (np.where(ok, (j[None, :] - jm[:, None]) * (np.nan_to_num(L) - lm[:, None]), 0)).sum(1)
    b = np.where((n >= 5) & (sxx > 0), sxy / np.maximum(sxx, 1e-9), np.nan) / BLOCK
    return b


cal = pd.read_parquet(CACHE / "cal2.parquet") if (CACHE / "cal2.parquet").exists() else load_cal()
SPECS = {"trs36": (6, True), "trs48": (8, True), "trs60": (10, True), "trs84": (14, True), "tra60": (10, False)}
new = {k: np.zeros(len(cal)) for k in SPECS}
t0 = time.time()
for T, idx in cal.groupby("T").groups.items():
    T = int(T)
    pos = cal.index.get_indexer(idx)
    rows = cal.iloc[pos]
    s, h = rows.s.values, rows.h.values
    for name, (nb, rel) in SPECS.items():
        b = slopes(p, T, nb, rel)
        z = np.where(np.isfinite(b[s]), np.clip(b[s] * (h + 6), -0.5, 0.5), 0.0)
        new[name][pos] = z
for k, v in new.items():
    cal[k] = v
P(f"trend signals built in {time.time() - t0:.0f}s; share nonzero: " + " ".join(f"{k}:{(v != 0).mean():.2f}" for k, v in new.items()))
cal.to_parquet(CACHE / "cal3.parquet", index=False)
P("signal sd by name: " + " ".join(f"{k}:{np.std(v[v != 0]):.3f}" for k, v in new.items()))


def timed(name, cols, **kw):
    t1 = time.time()
    r = run_nested(cal, make_Z=lambda d: d[cols].values, verbose=kw.pop("verbose", False), **kw)
    P(line(name, r) + f"   ({time.time() - t1:.0f}s)")
    return r


timed("E0 production", FE)
for k in SPECS:
    timed(f"+ {k}", FE + [k], verbose=(k == "trs60"))
timed("+ trs36 + trs84", FE + ["trs36", "trs84"])
timed("+ trs60 + tra60", FE + ["trs60", "tra60"])
OUT.close()
