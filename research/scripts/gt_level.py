# How should the per-series level be estimated? Compare level estimators against the realised 19-month mean,
# after removing the (oracle) group growth, to see whether long windows / deflated levels beat the 12-month mean.
import numpy as np, pandas as pd
from celeris.panel import get_panel
from celeris.models.features import _filled
p = get_panel()
fam = pd.Series(p.family).astype(str); reg = pd.Series(p.region).astype(str)
pt = p.att.Powertrain_Application.astype(str)
for o in ["2023-03", "2024-03", "2025-03"]:
    T = p.mpos[o]
    Yf, known = _filled(p, T)
    ok = (p.first <= T - 47) & (p.eol_idx > T + 19) & p.active[:, T + 1:T + 20].all(1)
    fut = np.nanmean(p.Yu[:, T + 1:T + 20], 1)
    m = lambda a, b: Yf[:, T - b + 1:T - a + 1].mean(1)   # months a..b back (a inclusive from 0)
    L12, L24, L36, L48 = m(0, 12), m(0, 24), m(0, 36), m(0, 48)
    P12, P24, P36 = m(12, 24), m(24, 36), m(36, 48)
    g = (fam + "|" + reg + "|" + pt).values
    df = pd.DataFrame(dict(g=g, ok=ok, fut=fut, L12=L12, P12=P12, P24=P24, P36=P36))
    d = df[df.ok].copy()
    G = d.groupby("g")[["fut", "L12", "P12", "P24", "P36"]].transform("sum")
    # deflate by fixed-composition group ratios (data <= T for history; oracle for future)
    r1 = G.L12 / G.P12; r2 = G.L12 / G.P24; r3 = G.L12 / G.P36; rf = G.fut / G.L12
    est = {"L12": d.L12,
           "L24d": (d.L12 + d.P12 * r1) / 2,
           "L36d": (d.L12 + d.P12 * r1 + d.P24 * r2) / 3,
           "L48d": (d.L12 + d.P12 * r1 + d.P24 * r2 + d.P36 * r3) / 4,
           "L24raw": (d.L12 + d.P12) / 2}
    out = {}
    for k, v in est.items():
        pred = v * rf              # oracle group growth
        out[k] = np.abs(pred - d.fut).sum() / d.fut.sum()
    # weighted combos
    for w in [0.3, 0.5, 0.7]:
        v = w * est["L12"] + (1 - w) * est["L36d"]
        out[f"{w}L12+{1-w:.1f}L36d"] = np.abs(v * rf - d.fut).sum() / d.fut.sum()
    print(o, "n", len(d), {k: round(x, 4) for k, x in out.items()})
