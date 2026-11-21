# Compare gbm_v2 series-total error with simple long-window level estimators using ESTIMATED (not oracle) growth.
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from celeris.panel import get_panel
from celeris.models.features import _filled
from celeris.backtest import load_preds
p = get_panel()
res = load_preds(["gbm_v2"])
fam = pd.Series(p.family).astype(str); reg = pd.Series(p.region).astype(str)
pt = p.att.Powertrain_Application.astype(str)
g = (fam + "|" + reg + "|" + pt).values
for o in ["2023-03", "2023-09", "2024-03", "2024-09", "2025-03"]:
    T = p.mpos[o]
    Yf, known = _filled(p, T)
    ok = (p.first <= T - 47) & (p.eol_idx > T + 19) & p.active[:, T + 1:min(T + 20, p.T_end + 1)].all(1)
    hz = min(19, p.T_end - T)
    fut = np.nanmean(p.Yu[:, T + 1:T + 1 + hz], 1)
    m = lambda a, b: Yf[:, T - b + 1:T - a + 1].mean(1)
    L12, P12, P24, P36 = m(0, 12), m(12, 24), m(24, 36), m(36, 48)
    d = pd.DataFrame(dict(g=g, ok=ok, fut=fut, L12=L12, P12=P12, P24=P24, P36=P36))
    r = res[(res.Origin == o)].groupby("s")[["gbm_v2", "actual"]].mean()
    d["gbm"] = r.gbm_v2.reindex(np.arange(p.S)).values
    d = d[d.ok & d.gbm.notna()].copy()
    G = d.groupby("g")[["L12", "P12", "P24", "P36"]].transform("sum")
    r1 = G.L12 / G.P12; r2 = G.L12 / G.P24; r3 = G.L12 / G.P36
    gyoy = r1  # estimated growth per year
    L36d = (d.L12 + d.P12 * r1 + d.P24 * r2) / 3
    def w(pred): return round(np.abs(pred - d.fut).sum() / d.fut.sum(), 4)
    out = {"gbm_v2": w(d.gbm), "L12": w(d.L12), "L12*g^(h/12)": w(d.L12 * gyoy ** 0.8),
           "L36d": w(L36d), "L36d*g": w(L36d * gyoy ** 0.8), "0.5mix*g": w((0.5 * d.L12 + 0.5 * L36d) * gyoy ** 0.8),
           "agg fut/gbm": round(d.fut.sum() / d.gbm.sum(), 3), "agg fut/L12": round(d.fut.sum() / d.L12.sum(), 3)}
    # oracle: GBM shape but L36d-mix level
    print(o, len(d), out)
