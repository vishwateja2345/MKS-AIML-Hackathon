"""Two-stage nested correction: linear group/macro correction, then a shrunk WAPE-optimal multiplier per cell
(region x calendar month, family x calendar month, ...) learned on the training rows' stage-1 residuals."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
from lb_nested import report, D, EVAL, LV, p

BEST = ["lm", "evr", "icer", "gg", "gmr"]
D = D.copy()
D["reg"] = p.region[D.s.values]
D["fam"] = p.family[D.s.values]
D["pt"] = p.att.Powertrain_Application.values[D.s.values]
D["mon"] = p.month_num[D.t.values]
D["cyc"] = p.att.Intermittency_Class.values[D.s.values]
D["hb"] = pd.cut(D.h, [0, 3, 6, 12, 19]).astype(str)
ev = D[D["T"].isin(EVAL)]


def wopt(a, f):
    ok = f > 0
    if ok.sum() == 0:
        return 1.0
    r = a[ok] / f[ok]; w = f[ok]; o = np.argsort(r); r, w = r[o], w[o]; c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])


def two_stage(cells, shrink_n=2000.0, min_train_T=38, ridge=1e-3):
    pred = np.empty(len(ev))
    for To in EVAL:
        tr = D[(D["T"] < To) & (D.t <= To) & (D["T"] >= min_train_T)]
        b, _ = LV.fit_beta(tr.A.values, tr.F.values, tr[BEST].values, ridge=ridge)
        f1 = tr.F.values * np.clip(np.exp(tr[BEST].values @ b), 0.5, 2)
        m = ev["T"].values == To
        e = ev[m]
        pe = e.F.values * np.clip(np.exp(e[BEST].values @ b), 0.5, 2)
        if cells:
            key_tr = tr[cells].astype(str).agg("|".join, axis=1).values
            key_e = e[cells].astype(str).agg("|".join, axis=1).values
            mult = {}
            A = tr.A.values
            for k in np.unique(key_tr):
                idx = key_tr == k
                n = idx.sum()
                w = n / (n + shrink_n)
                mult[k] = np.exp(w * np.log(np.clip(wopt(A[idx], f1[idx]), 0.5, 2)))
            pe = pe * np.array([mult.get(k, 1.0) for k in key_e])
        pred[m] = pe
    return pred


report("base", ev.F.values, ev)
report("stage1 only (min_train_T=38)", two_stage(None), ev)
for cells in [["reg", "mon"], ["fam", "mon"], ["reg", "fam"], ["pt", "hb"], ["cyc"], ["reg"], ["mon"]]:
    for sh in [500.0, 5000.0]:
        report(f"two-stage {cells} shrink_n={sh}", two_stage(cells, sh), ev)
