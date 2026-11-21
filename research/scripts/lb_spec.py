"""Which macro specification explains group yoy growth? matched-sample yoy growth of group demand."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
from celeris.panel import get_panel, MACRO_COLS
p = get_panel()
T = p.T_end
months = np.array(p.months[:T + 1])
Y = p.history(T, "Y")[:, :T + 1].astype(float)
Yi = pd.DataFrame(Y.T).interpolate(limit_area="inside").T.values
act = p.active[:, :T + 1]
pt = p.att.Powertrain_Application.values
age = np.arange(T + 1)[None, :] - p.first[:, None]
mac = p.macro
def yoy_group(sel):
    """matched-sample yoy log growth per month t (series active and observed at t and t-12, age>=24 at t)."""
    g = np.full(T + 1, np.nan)
    for t in range(12, T + 1):
        ok = sel & act[:, t] & act[:, t - 12] & ~np.isnan(Yi[:, t]) & ~np.isnan(Yi[:, t - 12]) & (age[:, t] >= 24)
        if ok.sum() >= 8:
            a, b = Yi[ok, t].sum(), Yi[ok, t - 12].sum()
            if a > 0 and b > 0:
                g[t] = np.log(a / b)
    return g
lo = p.mpos["2021-07"]   # avoid covid base effects
cols = np.arange(lo, T + 1)
res = []
for f in sorted(set(p.family)):
    for k in ["EV", "ICE", "Universal"]:
        sel = (p.family == f) & (pt == k)
        if sel.sum() < 10:
            continue
        g = yoy_group(sel)
        y = g[cols]
        okm = ~np.isnan(y)
        ex = (f == "Electrical Assemblies") & (months[cols] <= "2023-09")
        okm &= ~ex
        out = {}
        for spec in ["d12", "lvl"]:
            best = (-9, None, None)
            for ind in MACRO_COLS:
                for L in range(0, 7):
                    x = mac[ind].values
                    if spec == "d12":
                        z = x[cols - L] - x[cols - L - 12]
                    else:
                        z = x[cols - L]
                    X = np.column_stack([np.ones(okm.sum()), z[okm]])
                    b = np.linalg.lstsq(X, y[okm], rcond=None)[0]
                    r = y[okm] - X @ b
                    r2 = 1 - r.var() / y[okm].var()
                    if r2 > best[0]:
                        best = (r2, f"{ind[:10]}@{L}", b)
            out[spec] = best
        print(f"{f[:12]:12s} {k:9s} n={sel.sum():4d} sd(yoy)={np.nanstd(y[okm]):.3f}  d12: R2={out['d12'][0]:.2f} {out['d12'][1]} b={out['d12'][2][1]:.4f} a={out['d12'][2][0]:.3f}"
              f" | lvl: R2={out['lvl'][0]:.2f} {out['lvl'][1]} b={out['lvl'][2][1]:.4f}")
