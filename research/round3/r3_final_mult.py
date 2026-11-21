"""Round 3: sanity check of the final correction multipliers (final forecast / six-learner base mean) by family and horizon."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from celeris.models import recipe  # noqa: E402
from celeris.panel import get_panel  # noqa: E402

CACHE = ROOT / "scratch" / "r3_cache"
OUT = open(CACHE / "final_mult.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)


p = get_panel()
T = p.mpos["2026-10"]
z = np.load(ROOT / "outputs" / "backtest" / "final_members.npz", allow_pickle=False)
base = np.mean([np.clip(z[n], 0, None) for n in recipe.MEMBER_NAMES], axis=0)
fd = pd.read_parquet(ROOT / "outputs" / "forecast" / "forecast_detail.parquet")
s = np.array([p.kpos[(a, b)] for a, b in zip(fd.SKU_ID, fd.Region)])
t = np.array([p.mpos[d] for d in fd.Date])
h = t - T
fd["s"], fd["h"] = s, h
fd["base"] = base[s, h - 1]
reg = fd[(fd.Method.str.contains("LightGBM")) & ~fd.Method.str.contains("event") & (fd.base > 1)].copy()
reg["mult"] = reg.P50 / reg.base
P(f"rows {len(reg):,}; units: base {reg.base.sum():,.0f} final P50 {reg.P50.sum():,.0f} ratio {reg.P50.sum() / reg.base.sum():.4f}")
P("\nratio of final P50 to base by family (unit-weighted):")
g = reg.groupby("Product_Family")[["P50", "base"]].sum()
P((g.P50 / g.base).round(4).to_string())
P("\nby horizon bucket:")
reg["hb"] = pd.cut(reg.h, [0, 3, 6, 9, 12, 15, 19])
g = reg.groupby("hb", observed=True)[["P50", "base"]].sum()
P((g.P50 / g.base).round(4).to_string())
P("\nrow-level multiplier distribution (rows with P50 >= 10):")
big = reg[reg.P50 >= 10]
P(big["mult"].describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(3).to_string())
P("\nby powertrain:")
app = p.att.Powertrain_Application.values[reg.s.values]
g = reg.assign(app=app).groupby("app")[["P50", "base"]].sum()
P((g.P50 / g.base).round(4).to_string())
OUT.close()
