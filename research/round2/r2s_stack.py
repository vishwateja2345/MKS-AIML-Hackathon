"""r2s: row-level stacking data for nested combination / post-correction experiments.

For every origin T with cached ensemble member matrices (scratch/r2s_cache/ens_T{T}.npz, produced by
scratch/r2s_extra_origins.py with the production celeris.models.ensemble code, targets <= T), build the
eval-frame rows (celeris.backtest.eval_frame: series alive at T, months T+1..min(T+19, 2026-10) with a known actual)
with: member forecasts, the leak-free structural / seasonal baselines, and the r2s correction signals computed on
the ensemble mean (only scored cells enter aggregates, exactly as recipe.combine_backtest does).

For the 5 backtest origins, the saved production member preds (outputs/backtest/preds_ens_*.parquet) are used, so
the evaluated base equals production exactly.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from celeris import config as C
from celeris.backtest import eval_frame
from celeris.panel import Panel, get_panel
from celeris.models import baselines as B
from celeris.models import structural, launch, postprocess

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2s_signals as SG  # noqa: E402

CACHE = C.ROOT / "scratch" / "r2s_cache"
MEMBERS = ["ens_tw", "ens_twf2", "ens_twf2b"]
SIG_KEEP = None   # keep all signals


def cached_origins() -> list[int]:
    out = []
    for f in CACHE.glob("ens_T*.npz"):
        out.append(int(f.stem.split("T")[1]))
    return sorted(out)


def member_matrices(p: Panel, T: int) -> dict:
    z = np.load(CACHE / f"ens_T{T}.npz")
    return {f"ens_{k}": z[k] for k in z.files}


def _saved_members(p: Panel, o: str) -> dict:
    T = p.mpos[o]
    out = {}
    for n in MEMBERS:
        f = pd.read_parquet(C.BACKTEST_DIR / f"preds_{n}.parquet")
        f = f[f.Origin == o]
        a = np.zeros((p.S, 19))
        a[f.s.values, f.h.values - 1] = f.pred.values
        out[n] = a
    return out


def build_rows(p: Panel, T: int, use_saved: bool = False) -> pd.DataFrame:
    t0 = time.time()
    fr = eval_frame(p, T)
    s, h = fr.s.values, fr.h.values - 1
    if use_saved:
        Ms = _saved_members(p, p.months[T])
    else:
        Ms = member_matrices(p, T)
    d = pd.DataFrame({"T": T, "Origin": p.months[T], "s": s, "t": fr.t.values, "h": h + 1,
                      "actual": fr.actual.values})
    for n in MEMBERS:
        d[n] = np.clip(Ms[n][s, h], 0, None)
    # the backtest only scores eval-frame rows: base matrix with 0 elsewhere, exactly as combine_backtest
    F = np.zeros((p.S, 19))
    F[s, h] = d[MEMBERS].mean(1).values
    mask = np.zeros((p.S, 19), dtype=bool)
    mask[s, h] = True
    d["ens"] = F[s, h]
    # production post-processing on this base (same call as recipe.combine_backtest)
    G = postprocess.apply(p, T, F)
    d["prodpost"] = G[s, h]
    # components of the production post-processing
    from celeris.models import macro_adjust as MA
    d["m_macro"] = MA.multipliers(p, T, 19, shrink=postprocess.MACRO_SHRINK)[s, h]
    d["m_ev"] = MA.ev_multipliers(p, T, 19, postprocess.EV_SHRINK)[s, h]
    # leak-free classical members
    for name, fn in (("structural", structural.predict), ("seasonal_ma", B.seasonal_ma),
                     ("naive_seasonal", B.naive_seasonal), ("launch", launch.predict)):
        d[name] = np.clip(np.nan_to_num(np.asarray(fn(p, T, 19), dtype=float)[s, h]), 0, None)
    Z = SG.signals(p, T, F, mask)
    for k, v in Z.items():
        d["z_" + k] = v[s, h].astype(np.float32)
    print(f"  rows @ {p.months[T]} (T={T}): {len(d):,}  {time.time() - t0:.1f}s", flush=True)
    return d


def build(p: Panel | None = None, extra: list[int] | None = None) -> pd.DataFrame:
    p = p or get_panel()
    parts = []
    bt = [p.mpos[o] for o in C.BACKTEST_ORIGINS]
    extra = extra if extra is not None else [T for T in cached_origins() if T not in bt]
    for T in sorted(extra):
        parts.append(build_rows(p, T))
    for T in bt:
        parts.append(build_rows(p, T, use_saved=True))
    D = pd.concat(parts, ignore_index=True)
    D["is_bt"] = D["T"].isin(bt)
    return D
