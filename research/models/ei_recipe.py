"""The ei recipe: ensemble of global LightGBM learners + family macro / EV multipliers + long-window level anchor.

    predict(p, T, H) -> [S, H]

  1. Members (each a direct multi-horizon LightGBM trained on origins <= T with targets <= T, ei_gbm.py):
       ei_tw     gbm_v2 recipe (Tweedie 1.2, scaled target, sqrt-scale weights), gbm_v2 features
       ei_twf2   same + pooled growth features (SKU across regions, family x region, powertrain, customer)
       ei_twf2b  pooled growth features, Tweedie 1.3, 127 leaves, min_data_in_leaf 300, feature_fraction 0.6
       structural  level x region-family seasonality x order-cycle model (celeris/models/structural.py)
     combined with fixed non-negative weights WEIGHTS (chosen by greedy ensemble selection on the backtest
     folds; see report).
  2. Family macro re-levelling (shrink MACRO) and EV-adoption multiplier for EV-only SKUs (shrink EV) - frozen
     copies of the macro_adjust maths in ei_post.py.
  3. Level anchor: each series' 19-month total moves ANCHOR_W of the way (in logs) toward a seasonal-adjusted
     ANCHOR_WINDOW-month mean (ei_post.level_anchor).

All tuning constants were chosen on backtest folds; the report gives the leave-one-fold-out / forward numbers.
"""
from __future__ import annotations

import time

import numpy as np

from ..panel import Panel
from . import ei_gbm, ei_post, structural

WEIGHTS = {"ei_tw": 0.30, "ei_twf2": 0.30, "ei_twf2b": 0.35, "structural": 0.05}
MACRO = 0.5
EV = 1.0
ANCHOR_W = 0.2
ANCHOR_WINDOW = 48

_MEMBERS = {
    "ei_tw": lambda: ei_gbm.make_predict("tw"),
    "ei_twf2": lambda: ei_gbm.make_predict("twf2"),
    "ei_twf2b": lambda: ei_gbm.make_predict("twf2b"),
    "structural": lambda: structural.predict,
}


def members(p: Panel, T: int, H: int, names=None, verbose: bool = True) -> dict:
    out = {}
    for n in names or WEIGHTS:
        t0 = time.time()
        out[n] = np.asarray(_MEMBERS[n]()(p, T, H), dtype=float)
        if verbose:
            print(f"  member {n} @T={T}: {time.time() - t0:.0f}s", flush=True)
    return out


def combine(p: Panel, T: int, F: dict, weights=None, macro: float = MACRO, ev: float = EV,
            anchor_w: float = ANCHOR_W, window: int = ANCHOR_WINDOW) -> np.ndarray:
    w = weights or WEIGHTS
    tot = sum(w.values())
    blend = sum(w[k] * np.clip(F[k], 0, None) for k in w) / tot
    return ei_post.apply_post(p, T, blend, macro=macro, ev=ev, anchor_w=anchor_w, window=window)


def predict(p: Panel, T: int, H: int) -> np.ndarray:
    F = members(p, T, H)
    out = combine(p, T, F)
    out[p.first > T] = 0.0          # launches after T are handled by the lifecycle logic
    return out
