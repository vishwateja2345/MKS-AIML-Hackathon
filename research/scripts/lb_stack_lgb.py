"""Nested LightGBM 'level model' stacker: multiplier k(x) fitted by weighted L1 on A/F (== WAPE objective)."""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scratch")
import numpy as np, pandas as pd
import lightgbm as lgb
from lb_nested import nested, report, D, EVAL, LV, p

app = p.att.Powertrain_Application.values
D = D.copy()
D["fam_c"] = p.att.Product_Family_code.values[D.s.values]
D["pt_c"] = p.att.Powertrain_Application_code.values[D.s.values]
D["reg_c"] = p.att.Region_code.values[D.s.values]
D["age"] = np.clip(D["T"].values - p.first[D.s.values], -1, 120)
D["month"] = p.month_num[D.t.values]
D["lF"] = np.log1p(D.F.values)
ev = D[D["T"].isin(EVAL)]
report("base", ev.F.values, ev)
pr_lin, e_lin, _ = nested(["lm", "evr", "icer", "gg", "gmr"], ridge=1e-3)
report("linear nested lm+evr+icer+gg+gmr", pr_lin, e_lin)

SETS = {
    "grp": ["lm", "evr", "icer", "gg", "gmr", "h", "pt_c", "fam_c"],
    "grp+age": ["lm", "evr", "icer", "gg", "gmr", "h", "pt_c", "fam_c", "age"],
    "grp+ser": ["lm", "evr", "icer", "gg", "gmr", "h", "pt_c", "fam_c", "age", "smr", "sl3", "lF"],
}


def stack(cols, rounds=150, leaves=8, mdl=3000, lr=0.05, lin_init=False):
    pred = np.empty(len(ev))
    for To in EVAL:
        tr = D[(D["T"] < To) & (D.t <= To) & (D.F > 0)]
        y = (tr.A / tr.F).clip(0, 20).values
        init = np.ones(len(tr))
        ds = lgb.Dataset(tr[cols], y, weight=tr.F.values, init_score=init, categorical_feature=[c for c in ["pt_c", "fam_c"] if c in cols])
        prm = dict(objective="l1", learning_rate=lr, num_leaves=leaves, min_data_in_leaf=mdl, feature_fraction=0.9,
                   bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=2, seed=3,
                   boost_from_average=False)
        mdl_ = lgb.train(prm, ds, num_boost_round=rounds)
        m = ev["T"].values == To
        k = 1.0 + mdl_.predict(ev[m][cols])
        pred[m] = ev[m].F.values * np.clip(k, 0.5, 2.0)
    return pred


t0 = time.time()
for name, cols in SETS.items():
    for rounds, leaves in [(100, 8), (300, 8), (300, 16)]:
        pr = stack(cols, rounds, leaves)
        report(f"lgb-stack {name} r={rounds} l={leaves}", pr, ev)
print(f"{time.time() - t0:.0f}s")
