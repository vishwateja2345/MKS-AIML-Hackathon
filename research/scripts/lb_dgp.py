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
excl = ((mm >= "2020-02") & (mm <= "2020-09"))
mac = p.macro
def fit(y, X):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ b
    return b, float((r ** 2).sum())
rows = []
groups = [(f, k) for f in sorted(set(p.family)) for k in ["EV", "ICE", "Universal"]]
for f, k in groups + [(f, None) for f in sorted(set(p.family))]:
    sel = full & (p.family == f) & ((pt == k) if k else True)
    if sel.sum() < 8:
        continue
    y = np.log(np.maximum(Yi[sel][:, cols].sum(0), 1))
    ex = excl | ((f == "Electrical Assemblies") & (mm >= "2021-03") & (mm <= "2022-12"))
    X0 = np.column_stack([np.ones(len(y)), D, tt])
    _, rss0 = fit(y[~ex], X0[~ex])
    best = []
    for ind in MACRO_COLS:
        xall = mac[ind].values
        for L in range(0, 7):
            x = xall[cols - L]
            X = np.column_stack([X0, x])
            b, rss = fit(y[~ex], X[~ex])
            best.append((1 - rss / rss0, ind[:14], L, b[-1]))
    best.sort(reverse=True)
    # best pair
    top = best[:6]
    rows.append((f[:12], k, int(sel.sum()), round(np.std(y[~ex] - X0[~ex] @ fit(y[~ex], X0[~ex])[0]), 4),
                 [(round(a, 2), b, c, round(d, 4)) for a, b, c, d in best[:3]]))
for r in rows:
    print(r)
