"""Round 4: stack variants, scored strictly nested (the evidence table of docs/METHODOLOGY.md, "The stacked forecast").

Reads the pipeline's own tables: recipe.stack_table(p) holds our corrected forecast and the three external forecasts at every
calibration origin. For a backtest fold at origin o the weights are fitted on rows of earlier origins with target months <= o and
scored on the rows of o. Variants: equal weights (production), shrinking fitted weights toward equal weights, row-WAPE-only weights,
penalised weights, stronger penalties, a fitted global scale, free non-negative coefficients, equal-weight subsets of the members;
and our nested correction applied on top of the stack.

The "one more component" rows of the table were produced the same way with extra Astra specifications, computed by
    python external/astra/run_origins.py --raw data/raw --work outputs/external/astra_clean --out x.parquet \
        --names AdaptiveCalendar WithinContractTrend DriverBank CrossRegionTrend Prediction Structural ML --origins ...
and added to the stack table as further columns. Output: scratch/r4_cache/stack_variants.txt
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from celeris import config as C  # noqa: E402
from celeris.backtest import load_preds  # noqa: E402
from celeris.models import correction, recipe, stack  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r4_cache"
CACHE.mkdir(parents=True, exist_ok=True)
OUT = open(CACHE / "stack_variants.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


p = get_panel()
res = load_preds(recipe.MEMBER_NAMES, p)
d = recipe.stack_table(p, res)
d = d[d.actual.notna()].reset_index(drop=True)
d["region"] = p.att.Region.values[d.s.values]
BT = C.BACKTEST_ORIGINS
NAMES = stack.NAMES
X = {c: np.clip(d[c].values.astype(float), 0, None) for c in NAMES}
a_all = d.actual.values.astype(float)
g_fam = d.groupby(["Origin", "t", "fam"]).ngroup().values
g_reg = d.groupby(["Origin", "t", "region"]).ngroup().values
g_tot = d.groupby(["Origin", "t"]).ngroup().values


def agg_wape(a, f, g):
    A, F = np.bincount(g, weights=a), np.bincount(g, weights=f)
    return np.abs(A - F).sum() / A.sum()


def fit(idx, lam_f, lam_t, scale=False, free=False):
    A = a_all[idx]
    Z = np.stack([X[c][idx] for c in NAMES])
    gf, gt = pd.factorize(g_fam[idx])[0], pd.factorize(g_tot[idx])[0]
    Af, At, tot = np.bincount(gf, weights=A), np.bincount(gt, weights=A), A.sum()
    n = len(NAMES)

    def unpack(th):
        if free:
            return np.exp(th[:n]), 1.0
        w = np.exp(th[:n] - th[:n].max())
        return w / w.sum(), (np.exp(th[n]) if scale else 1.0)

    def obj(th):
        w, k = unpack(th)
        f = k * (w @ Z)
        v = np.abs(A - f).sum()
        v += lam_f * np.abs(Af - np.bincount(gf, weights=f)).sum() + lam_t * np.abs(At - np.bincount(gt, weights=f)).sum()
        return v / tot

    th0 = np.full(n + (1 if scale and not free else 0), np.log(1.0 / n) if free else 0.0)
    r = minimize(obj, th0, method="Powell", options=dict(xtol=1e-3, ftol=1e-7, maxiter=4000))
    return unpack(r.x)


def nested(label, lam_f=0.0, lam_t=0.0, scale=False, free=False, fixed=None):
    out = np.zeros(len(d))
    for o in BT:
        T = p.mpos[o]
        te = (d.Origin == o).values
        if fixed is not None:
            w, k = np.asarray(fixed, float), 1.0
        else:
            w, k = fit(np.flatnonzero(((d["T"] < T) & (d.t <= T)).values), lam_f, lam_t, scale, free)
        out[te] = k * (w @ np.stack([X[c][te] for c in NAMES]))
    m = d.Origin.isin(BT).values
    a, f = a_all[m], out[m]
    P(f"{label:<44} row {np.abs(a - f).sum() / a.sum():.4f} fam-m {agg_wape(a, f, g_fam[m]):.4f} reg-m {agg_wape(a, f, g_reg[m]):.4f} "
      f"tot-m {agg_wape(a, f, g_tot[m]):.4f} bias {(f.sum() - a.sum()) / a.sum():+.4f}")
    return out


m = d.Origin.isin(BT).values
a = a_all[m]
for c in NAMES:
    f = X[c][m]
    P(f"member {c:<24} row {np.abs(a - f).sum() / a.sum():.4f} fam-m {agg_wape(a, f, g_fam[m]):.4f} reg-m {agg_wape(a, f, g_reg[m]):.4f} "
      f"tot-m {agg_wape(a, f, g_tot[m]):.4f} bias {(f.sum() - a.sum()) / a.sum():+.4f}")
P("")
nested("equal weights (production)", fixed=np.full(len(NAMES), 1.0 / len(NAMES)))
nested("row WAPE only", 0, 0)
nested("penalties 0.25 / 0.25", 0.25, 0.25)
nested("penalties 0.5 / 0.5", 0.5, 0.5)
nested("penalties 1.0 / 1.0", 1.0, 1.0)
nested("row WAPE only + scale", 0, 0, scale=True)
nested("penalties 0.25 + scale", 0.25, 0.25, scale=True)
nested("free coefficients, row WAPE only", 0, 0, free=True)
nested("free coefficients, penalties 0.25", 0.25, 0.25, free=True)

# fitted weights shrunk toward equal weights, and equal-weight subsets of the members
import itertools  # noqa: E402

n = len(NAMES)
m = d.Origin.isin(BT).values
a = a_all[m]
for lab, (lf, lt) in {"row-only fit": (0.0, 0.0), "penalised fit (0.25 / 0.25)": (0.25, 0.25)}.items():
    W = {o: fit(np.flatnonzero(((d["T"] < p.mpos[o]) & (d.t <= p.mpos[o])).values), lf, lt)[0] for o in BT}
    for lam in (0.0, 0.5, 1.0):
        out = np.zeros(len(d))
        for o in BT:
            te = (d.Origin == o).values
            out[te] = ((1 - lam) * W[o] + lam / n) @ np.stack([X[c][te] for c in NAMES])
        f = out[m]
        P(f"{lab + ', shrunk ' + format(lam, '.1f') + ' toward equal':<56} row {np.abs(a - f).sum() / a.sum():.4f} "
          f"fam-m {agg_wape(a, f, g_fam[m]):.4f} reg-m {agg_wape(a, f, g_reg[m]):.4f} tot-m {agg_wape(a, f, g_tot[m]):.4f} "
          f"bias {(f.sum() - a.sum()) / a.sum():+.4f}")
P("")
for r in range(1, n):
    for sub in itertools.combinations(NAMES, r):
        f = np.mean([X[c][m] for c in sub], axis=0)
        P(f"equal weights over {', '.join(sub):<62} row {np.abs(a - f).sum() / a.sum():.4f} fam-m {agg_wape(a, f, g_fam[m]):.4f} "
          f"reg-m {agg_wape(a, f, g_reg[m]):.4f} tot-m {agg_wape(a, f, g_tot[m]):.4f} bias {(f.sum() - a.sum()) / a.sum():+.4f}")
P("")

# our nested correction on top of the stack
tbl = d.copy()
tbl["stack"] = np.nan
for o in recipe.CALIB_ORIGINS:
    idx = tbl.index[tbl.Origin == o]
    tbl.loc[idx, "stack"] = stack.blend(recipe.weights(p, p.mpos[o]), {n: tbl.loc[idx, n].values for n in NAMES})
cal = pd.concat([correction.calibration_rows(p, p.mpos[o], g[["s", "t", "h", "actual"]].reset_index(drop=True), g["stack"].values)
                 for o, g in tbl.groupby("Origin")], ignore_index=True)
fa, fb = [], []
for o in BT:
    T = p.mpos[o]
    g = tbl[tbl.Origin == o]
    F = np.zeros((p.S, C.HORIZON))
    F[g.s.values, g.h.values - 1] = g["stack"].values
    mask = np.zeros_like(F, dtype=bool)
    mask[g.s.values, g.h.values - 1] = True
    G = correction.correct(p, T, F, correction.fit(p, cal, T), mask)
    fa.append(g["stack"].values)
    fb.append(G[g.s.values, g.h.values - 1])
act = np.concatenate([tbl[tbl.Origin == o].actual.values for o in BT])
for lab, f in (("stack (equal weights, production)", np.concatenate(fa)), ("stack + our nested correction", np.concatenate(fb))):
    P(f"{lab:<44} row {np.abs(act - f).sum() / act.sum():.4f} bias {(f.sum() - act.sum()) / act.sum():+.4f}")
OUT.close()
print("ok")
