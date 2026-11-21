"""Is the GBM's level error predictable from info at T?  Uses the 15 cached origins (2021-09 .. 2025-03, step 3)."""
import warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300)
from celeris.panel import get_panel
from celeris.models import lb_gbm
from celeris.models.lb_level import _hist

p = get_panel()
H = 19
ORIGS = list(range(32, 75, 3))
pt = p.att.Powertrain_Application.values
evx = p.macro.EV_Adoption_Index.values
pmi = p.macro.ISM_Manufacturing_PMI.values
nvo = p.macro.New_Vehicle_Orders_Index.values
rows = []
for T in ORIGS:
    F = lb_gbm.base_forecast(p, T, H)
    Yi, ok = _hist(p, T)
    hmax = min(H, p.T_end - T)
    alive = p.alive_at(T)
    L12 = Yi[:, T - 11:T + 1].sum(1) / 12
    Lp12 = Yi[:, T - 23:T - 11].sum(1) / 12
    L24 = Yi[:, T - 23:T + 1].sum(1) / 24
    L36 = Yi[:, max(0, T - 35):T + 1].sum(1) / np.maximum(np.minimum(36, T + 1 - np.maximum(p.first, 0)), 1)
    G12 = F[:, :12].sum(1) / 12
    A = np.where(p.active[:, T + 1:T + 1 + hmax], np.nan_to_num(p.Yu[:, T + 1:T + 1 + hmax]), 0)
    actm = p.active[:, T + 1:T + 1 + hmax] & ~np.isnan(p.Yu[:, T + 1:T + 1 + hmax])
    Gs = (F[:, :hmax] * actm).sum(1)
    As = (A * actm).sum(1)
    age = T - p.first
    keep = alive & (L12 > 0) & (Gs > 0) & (actm.sum(1) >= min(hmax, 6))
    df = pd.DataFrame(dict(T=T, s=np.flatnonzero(keep), As=As[keep], Gs=Gs[keep], lG=np.log(G12[keep] / L12[keep]),
                           mom=np.log((L12[keep] + 1) / (Lp12[keep] + 1)), l24=np.log((L24[keep] + 1) / (L12[keep] + 1)),
                           l36=np.log((L36[keep] + 1) / (L12[keep] + 1)), age=age[keep], pt=pt[keep], fam=p.family[keep],
                           reg=p.region[keep], hmax=hmax,
                           dEV=evx[T + 1:T + 13].mean() - evx[T - 11:T + 1].mean(),
                           dPMI=pmi[T - 1:T + 11].mean() - pmi[T - 13:T - 1].mean(),
                           dNVO=nvo[T - 2:T + 10].mean() - nvo[T - 14:T - 2].mean()))
    rows.append(df)
D = pd.concat(rows, ignore_index=True)
D["y"] = np.log(D.As / D.Gs)
D["wt"] = D.Gs
print(len(D), "series-origins")


def wcorr(a, b, w):
    a = a - np.average(a, weights=w); b = b - np.average(b, weights=w)
    return np.average(a * b, weights=w) / np.sqrt(np.average(a * a, weights=w) * np.average(b * b, weights=w))


def wstats(d):
    yy = d.y.clip(-2, 2)
    return pd.Series({"n": len(d), "wmean_y": np.average(yy, weights=d.wt), "c_lG": wcorr(yy, d.lG, d.wt), "c_mom": wcorr(yy, d.mom, d.wt),
                      "c_l24": wcorr(yy, d.l24, d.wt), "c_l36": wcorr(yy, d.l36, d.wt)})


print(D.groupby("T").apply(wstats).round(3).to_string())
print(D.groupby("pt").apply(wstats).round(3).to_string())
D["ageb"] = pd.cut(D.age, [-1, 12, 24, 36, 60, 999])
print(D.groupby(["ageb"]).apply(wstats).round(3).to_string())
# simple pooled weighted regressions per origin: y ~ lG + l24 + mom (shows the stability of the coefficients)
for T, d in D.groupby("T"):
    yy = d.y.clip(-2, 2).values
    X = np.column_stack([np.ones(len(d)), d.lG, d.l24, d.mom])
    W = np.sqrt(d.wt.values)
    b = np.linalg.lstsq(X * W[:, None], yy * W, rcond=None)[0]
    print(T, p.months[T], "b(const, lG, l24, mom) =", np.round(b, 3))
D.to_parquet("scratch/lb_series_level.parquet")
