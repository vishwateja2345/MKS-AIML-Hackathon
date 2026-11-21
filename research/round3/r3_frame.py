"""Round 3: cache the calibration frame (all 20 calibration origins: six-learner base forecast, actual, correction signals)
plus leak-free per-row meta (family, series zero share at the origin, ...). Run once; later experiments only read it.

    python -P research/round3/r3_frame.py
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

from celeris.models import recipe  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
CACHE.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    t0 = time.time()
    p = get_panel()
    cal = recipe.calibration_frame(p)
    cal = cal.copy()
    cal["fam"] = pd.Categorical(p.family[cal.s.values])
    cal["reg"] = pd.Categorical(p.region[cal.s.values])
    cal["app"] = pd.Categorical(p.att.Powertrain_Application.values[cal.s.values])
    cal["chan"] = pd.Categorical(p.att.Sales_Channel.values[cal.s.values])
    zs = np.full(len(cal), np.nan)
    age = np.full(len(cal), np.nan)
    for T, idx in cal.groupby("T").groups.items():
        Y = p.history(int(T), "Y")[:, max(0, int(T) - 11):int(T) + 1].astype(float)
        act = p.active[:, max(0, int(T) - 11):int(T) + 1]
        z = ((np.nan_to_num(Y, nan=1.0) == 0) & act).sum(1) / np.maximum(act.sum(1), 1)
        pos = cal.index.get_indexer(idx)
        zs[pos] = z[cal.s.values[pos]]
        age[pos] = np.clip(int(T) - p.first[cal.s.values[pos]], -1, 200)
    cal["zero12"] = zs
    cal["age"] = age
    cal["mon_t"] = p.month_num[cal.t.values]
    cal.to_parquet(CACHE / "cal.parquet", index=False)
    print(f"calibration frame {cal.shape} saved in {time.time() - t0:.0f}s; origins {cal['T'].nunique()}", flush=True)
    print(cal.groupby("T").size().tail(6).to_string())
