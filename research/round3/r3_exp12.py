"""Round 3, experiment 12: which learners form the base forecast that the nested correction multiplies?

Production: equal-weight mean of the six learners. Variants re-weight the three base-feature learners (ens_*) against the
three level-feature learners (lvl_*) and refit the correction (its ratio signals depend on the base forecast), strictly
nested as in celeris.models.recipe.combine_backtest. Run with the cached member forecasts (no refit of any learner).
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from celeris import config as C  # noqa: E402
from celeris.backtest import bias, load_preds, wape  # noqa: E402
from celeris.models import correction, recipe  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

OUT = open(ROOT / "scratch" / "r3_cache" / "exp12.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


M = recipe.MEMBER_NAMES
p = get_panel()
recipe.calibrate(p)
res = load_preds(M, p)
extra = None
for n in M:
    d = pd.read_parquet(recipe._calib_path(n)).rename(columns={"pred": n})
    d = d[d.Origin.isin(recipe.EXTRA_CALIB)]
    extra = d if extra is None else extra.merge(d[["Origin", "s", "t", n]], on=["Origin", "s", "t"], how="inner")
frames = [res[["Origin", "s", "t", "h", "actual"] + M], extra]


def base_of(g: pd.DataFrame, w) -> np.ndarray:
    X = np.clip(g[M].values.astype(float), 0, None)
    w = np.asarray(w, float)
    return X @ (w / w.sum())


def nested(w):
    rows = []
    for fr in frames:
        for o, g in fr.groupby("Origin"):
            if o in recipe.CALIB_ORIGINS:
                rows.append(correction.calibration_rows(p, p.mpos[o], g, base_of(g, w)))
    cal = pd.concat(rows, ignore_index=True)
    base = pd.Series(base_of(res, w), index=res.index)
    out = base.copy()
    for o, idx in res.groupby("Origin").groups.items():
        T = p.mpos[o]
        g = res.loc[idx]
        F = np.zeros((p.S, C.HORIZON))
        F[g.s.values, g.h.values - 1] = base.loc[idx].values
        mask = np.zeros_like(F, dtype=bool)
        mask[g.s.values, g.h.values - 1] = True
        G = correction.correct(p, T, F, correction.fit(p, cal, T), mask)
        out.loc[idx] = G[g.s.values, g.h.values - 1]
    return base, out


def agg(pred):
    d = res[["Origin", "Date", "Product_Family", "actual"]].copy()
    d["pred"] = pred.values
    fm = d.groupby(["Origin", "Date", "Product_Family"])[["actual", "pred"]].sum()
    tm = d.groupby(["Origin", "Date"])[["actual", "pred"]].sum()
    return wape(fm.actual, fm.pred), wape(tm.actual, tm.pred)


VARIANTS = {
    "equal mean of six (production)": [1, 1, 1, 1, 1, 1],
    "level three only": [0, 0, 0, 1, 1, 1],
    "0.25 base / 0.75 level": [1, 1, 1, 3, 3, 3],
    "0.10 base / 0.90 level": [1, 1, 1, 9, 9, 9],
    "drop ens_tw": [0, 1, 1, 1, 1, 1],
    "base three only": [1, 1, 1, 0, 0, 0],
}
P("member order:", M)
for lab, w in VARIANTS.items():
    t0 = time.time()
    base, out = nested(w)
    fm, tm = agg(out)
    per = " ".join(f"{wape(res.actual[g], out[g]):.4f}" for _, g in res.groupby("Origin").groups.items())
    P(f"{lab:<34} base WAPE {wape(res.actual, base):.4f} | corrected WAPE {wape(res.actual, out):.4f} fam-m {fm:.4f} tot-m {tm:.4f} "
      f"bias {bias(res.actual, out):+.4f} | per fold {per}  ({time.time() - t0:.0f}s)")
OUT.close()
