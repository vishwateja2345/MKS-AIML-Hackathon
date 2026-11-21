"""Residual structure after the nested correction; alternative EV signal definitions."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
from lb_nested import nested, report, D, EVAL, LV, p
from celeris.backtest import wape, bias
from celeris.models import macro_adjust as MA

for T in EVAL + [93]:
    print(p.months[T], "pt_beta EV %.4f ICE %.4f | MA.ev_beta %.4f" % (LV.pt_beta(p, T, "EV"), LV.pt_beta(p, T, "ICE"), MA.ev_beta(p, T)))

pr, e, betas = nested(["lm", "ev", "ice", "gg"], ridge=1e-3)
e = e.copy()
e["P"] = pr
e["pt"] = p.att.Powertrain_Application.values[e.s.values]
e["fam"] = p.family[e.s.values]
e["reg"] = p.region[e.s.values]
e["age"] = e["T"] - p.first[e.s.values]
e["ageb"] = pd.cut(e.age, [-1, 12, 24, 48, 999]).astype(str)
e["hb"] = pd.cut(e.h, [0, 3, 6, 12, 19]).astype(str)


def tab(keys):
    g = e.groupby(keys)
    return pd.DataFrame({"wape_base": g.apply(lambda d: wape(d.A, d.F)), "wape_new": g.apply(lambda d: wape(d.A, d.P)),
                         "bias_base": g.apply(lambda d: bias(d.A, d.F)), "bias_new": g.apply(lambda d: bias(d.A, d.P)),
                         "share": g.A.sum() / e.A.sum()}).round(4)


for keys in [["T"], ["pt"], ["fam"], ["reg"], ["ageb"], ["hb"], ["T", "pt"]]:
    print(tab(keys).to_string())


def wopt(a, f):
    ok = f > 0
    r = a[ok] / f[ok]; w = f[ok]; o = np.argsort(r); r, w = r[o], w[o]; c = np.cumsum(w)
    return float(r[np.searchsorted(c, 0.5 * c[-1])])


A = e.A.values
for keys in [["T", "pt", "fam"], ["T", "reg"], ["T", "pt", "fam", "hb"], ["T", "t", "pt", "fam"], ["T", "ageb"], ["T", "fam", "reg"]]:
    Fn = e.P.values.copy()
    for _, idx in e.groupby(keys).indices.items():
        Fn[idx] = e.P.values[idx] * wopt(A[idx], e.P.values[idx])
    print("residual oracle", keys, round(wape(A, Fn), 4), "vs", round(wape(A, e.P.values), 4))
