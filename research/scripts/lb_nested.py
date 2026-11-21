"""Nested evaluation of the lb_level log-linear correction on the 5 backtest folds.

For evaluated origin To: training rows = cached origins T' < To, target months t <= To (actuals known at To).
beta fitted by WAPE minimisation (+ ridge). Also prints an in-sample (all folds) fit for reference."""
import sys, time, warnings, itertools
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
from celeris.panel import get_panel
from celeris import config as C
from celeris.backtest import wape, bias, attach_attributes
from celeris.models import lb_level as LV

p = get_panel()
D = pd.read_parquet("outputs/backtest/lb_cache/stack_rows.parquet")
EVAL = [p.mpos[o] for o in C.BACKTEST_ORIGINS]
fam = p.family


def fam_month_wape(d, col):
    g = pd.DataFrame({"T": d["T"].values, "t": d.t.values, "f": fam[d.s.values], "A": d.A.values, "P": col}).groupby(["T", "t", "f"])[["A", "P"]].sum()
    return wape(g.A, g.P)


def report(label, pred, d):
    folds = [wape(d.A[d["T"] == T], pred[d["T"].values == T]) for T in EVAL]
    print(f"{label:62s} WAPE {wape(d.A, pred):.4f} bias {bias(d.A, pred):+.4f} fam-month {fam_month_wape(d, pred):.4f} folds {[round(v, 4) for v in folds]}", flush=True)
    return wape(d.A, pred)


def nested(feats, ridge=1e-3, min_train_T=0, decay=None, gap_ok=True, max_lag=None, clip=(0.5, 2.0), verbose=False):
    ev = D[D["T"].isin(EVAL)]
    pred = np.empty(len(ev))
    betas = {}
    for To in EVAL:
        tr = D[(D["T"] < To) & (D.t <= To) & (D["T"] >= min_train_T)]
        if max_lag is not None:
            tr = tr[tr["T"] >= To - max_lag]
        A, F, Z = tr.A.values, tr.F.values, tr[feats].values
        if decay:
            w = np.exp(-(To - tr["T"].values) / decay)
            A, F = A * w, F * w
        b, _ = LV.fit_beta(A, F, Z, ridge=ridge)
        betas[To] = dict(zip(feats, np.round(b, 3)))
        m = ev["T"].values == To
        e = ev[m]
        lk = e[feats].values @ b
        pred[m] = e.F.values * np.clip(np.exp(lk), clip[0], clip[1])
    if verbose:
        for To, b in betas.items():
            print("   ", p.months[To], b)
    return pred, ev, betas


if __name__ == "__main__":
    ev = D[D["T"].isin(EVAL)]
    report("base (lb_gbm == gbm_v2)", ev.F.values, ev)
    # in-sample reference: fit on the 5 eval folds themselves (NOT leakage-free, upper bound)
    for feats in [["const"], ["lm"], ["ev"], ["ice"], ["gg"], ["ggs"], ["ramp"], ["y12"], ["lm", "ev", "ice"],
                  ["lm", "ev", "ice", "gg", "ramp", "y12", "const"]]:
        b, _ = LV.fit_beta(ev.A.values, ev.F.values, ev[feats].values, ridge=0)
        pr = ev.F.values * np.clip(np.exp(ev[feats].values @ b), 0.5, 2)
        report(f"IN-SAMPLE {'+'.join(feats)} b={np.round(b, 3)}", pr, ev)
    print("---- nested (leakage-free)")
    for feats in [["lm"], ["ev"], ["ice"], ["lm", "ev"], ["lm", "ev", "ice"], ["lm", "ev", "ice", "gg"],
                  ["lm", "ev", "ice", "ramp", "y12"], ["lm", "ev", "ice", "gg", "ramp", "y12"],
                  ["lm", "ev", "ice", "gg", "ramp", "y12", "const"]]:
        for ridge in [1e-3, 1e-2]:
            pr, e, betas = nested(feats, ridge=ridge)
            report(f"nested {'+'.join(feats)} ridge={ridge}", pr, e)
    pr, e, betas = nested(["lm", "ev", "ice", "gg", "ramp", "y12"], ridge=1e-3, verbose=True)
