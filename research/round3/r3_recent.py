"""Round 3: nested evaluation at the most recent (partial-horizon) calibration origins: what is the current bias regime?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_nested import *  # noqa: E402,F401

OUT = open(CACHE / "recent.txt", "w", encoding="utf-8")


def P(*a):
    print(*a, file=OUT, flush=True)
    print(*a, flush=True)


cal = load_cal()
FE = list(K.FEATURES)
recent = [62, 65, 68, 71, 74, 77, 80, 83, 86]       # 2024-03 .. 2026-03 (every quarter)
res = run_nested(cal, make_Z=lambda d: d[FE].values, origins=recent)
r = res["preds"]
P("origin(T)  month     rows   max_h  WAPE   bias(final)  bias(base mean)  ratio actual/final")
months = {62: "2024-03", 65: "2024-06", 68: "2024-09", 71: "2024-12", 74: "2025-03", 77: "2025-06", 80: "2025-09", 83: "2025-12", 86: "2026-03"}
for T, g in r.groupby("T"):
    P(f"{T:4d}  {months[T]}  {len(g):7d}  {int(g.h.max()):3d}  {wape(g.actual, g.pred):.4f}  {(g.pred.sum() - g.actual.sum()) / g.actual.sum():+.4f}  {(g.base.sum() - g.actual.sum()) / g.actual.sum():+.4f}  {g.actual.sum() / g.pred.sum():.4f}")
# the same restricted to horizons 1-9 so origins are comparable
P("\nhorizons 1-9 only:")
for T, g in r[r.h <= 9].groupby("T"):
    P(f"{T:4d}  {months[T]}  WAPE {wape(g.actual, g.pred):.4f}  bias {(g.pred.sum() - g.actual.sum()) / g.actual.sum():+.4f}")
q = r[r["T"] >= 77]
P(f"\norigins 2025-06..2026-03 pooled: WAPE {wape(q.actual, q.pred):.4f}, bias {(q.pred.sum() - q.actual.sum()) / q.actual.sum():+.4f}")
for k in (1.0, 1.01, 1.02, 1.03, 1.04):
    P(f"   x{k:.2f}: WAPE {wape(q.actual, q.pred * k):.4f}  bias {(q.pred.sum() * k - q.actual.sum()) / q.actual.sum():+.4f}")
OUT.close()
