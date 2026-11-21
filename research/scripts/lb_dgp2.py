"""How macro-driven are group totals? Fixed-composition group index, OLS with month dummies and drivers."""
import warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
from celeris.panel import get_panel, MACRO_COLS
p = get_panel()
T = p.T_end
months = np.array(p.months[:T + 1])
Y = p.history(T, "Y")[:, :T + 1].astype(float)
Yi = pd.DataFrame(Y.T).interpolate(limit_direction="both").T.values
pt = p.att.Powertrain_Application.values
lo = p.mpos["2021-01"]
cols = np.arange(lo, T + 1)
full = p.active[:, cols].all(1) & (p.region != "Middle East & Africa")
mo = p.month_num[cols]
D = np.column_stack([(mo == m).astype(float) for m in range(2, 13)])
tt = np.arange(len(cols), dtype=float)
mm = months[cols]
mac = p.macro
def fit(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return b, r
def lagged(ind, L):
    return mac[ind].values[cols - L]
for f in sorted(set(p.family)):
    for k in ["EV", "ICE", "Universal", None]:
        sel = full & (p.family == f) & ((pt == k) if k else True)
        if sel.sum() < 8:
            continue
        y = np.log(np.maximum(Yi[sel][:, cols].sum(0), 1))
        ex = ((f == "Electrical Assemblies") & (mm >= "2021-03") & (mm <= "2022-12"))
        X0 = np.column_stack([np.ones(len(y)), D])
        _, r0 = fit(y[~ex], X0[~ex])
        _, r0t = fit(y[~ex], np.column_stack([X0, tt])[~ex])
        # greedy: best single, then best pair (no trend)
        best1 = []
        for ind in MACRO_COLS:
            for L in range(0, 7):
                _, r = fit(y[~ex], np.column_stack([X0, lagged(ind, L)])[~ex])
                best1.append((r.std(), ind, L))
        best1.sort()
        s1, i1, L1 = best1[0]
        best2 = []
        for ind in MACRO_COLS:
            if ind == i1: continue
            for L in range(0, 7):
                b, r = fit(y[~ex], np.column_stack([X0, lagged(i1, L1), lagged(ind, L)])[~ex])
                best2.append((r.std(), ind, L, b[-2], b[-1]))
        best2.sort()
        s2 = best2[0]
        # residual autocorrelation for the pair model
        b, r = fit(y[~ex], np.column_stack([X0, lagged(i1, L1), lagged(s2[1], s2[2])])[~ex])
        ac1 = np.corrcoef(r[:-1], r[1:])[0, 1]
        print(f"{f[:12]:12s} {str(k):9s} n={sel.sum():4d} sd(season)={r0.std():.3f} sd(+trend)={r0t.std():.3f} "
              f"best1 {i1[:10]}@{L1} sd={s1:.3f} | +{s2[1][:10]}@{s2[2]} sd={s2[0]:.3f} b=({s2[3]:.4f},{s2[4]:.4f}) ac1={ac1:.2f}")
