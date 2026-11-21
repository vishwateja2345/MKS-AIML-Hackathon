"""Experiment specs for scratch/r2f_exp.py. A spec = member (tw / twf2 / twf2b production params, num_threads=2),
feature groups added to the member's production columns, optional dropped columns / param overrides, optional
feature builder key fb (("scale", level, a) = research/round2/r2f_scale.R2FScaleBuilder)."""
from .r2f_features import ALL_GROUPS


def spec(name, groups=(), member="twf2", **kw):
    d = dict(name=name, groups=tuple(groups), member=member)
    d.update(kw)
    return d


SPECS = {}


def add(*specs):
    for s in specs:
        SPECS[s["name"]] = s


# the first ten groups (round 1 of the study); g_all = all ten
ALL10 = ("lvl", "lvls", "lvlg", "ewm", "ds", "agg", "evp", "mdm", "gmr", "fmac")

add(spec("base"), spec("base_s99", params=dict(seed=99)))
for g in ALL_GROUPS:
    add(spec("g_" + g, (g,)))
add(spec("g_all", ALL10))
add(spec("g_all11", ALL10 + ("ramp",)))
for g in ALL10:                                   # leave one group out of g_all
    add(spec("lo_" + g, tuple(x for x in ALL10 if x != g)))
# g_all + one of the later groups
for g in ("struct", "pers", "slope", "share", "ramp"):
    add(spec("ga_" + g, ALL10 + (g,)))

# target-scale variants (research/round2/r2f_scale.py): scale' = scale x exp(a x log(L / scale))
for lv in ("fr36", "sa36", "sku36"):
    for a in (0.3, 0.5, 1.0):
        add(spec(f"sc_{lv}_{int(a * 10)}", ALL10, fb=("scale", lv, a)))
        add(spec(f"sc0_{lv}_{int(a * 10)}", (), fb=("scale", lv, a)))      # production twf2 columns, new scale
add(spec("g_all_s99", ALL10, params=dict(seed=99)))
# the other two production learners with the ten r2f groups (for an all-r2f ensemble)
add(spec("b_all", ALL10, member="twf2b"), spec("t_all", ALL10, member="tw"))

# which part of g_all matters: macro / EV path groups only, and macro + level groups
M3 = ("evp", "fmac", "mdm")
add(spec("m3", M3), spec("m3_lvl", M3 + ("lvl", "lvls")), spec("m3_lvlall", M3 + ("lvl", "lvls", "lvlg", "ewm", "ds", "gmr")))
# monotone level features (increasing in the scaled target)
MONO = {k: 1 for k in ("ma3", "ma6", "ma24", "ma36", "s1", "s2", "s3", "s_mean", "s_win", "lvl_post_switch", "x_L36d",
                       "x_med6w12", "x_tmean12", "x_lvl12_sa", "x_lvl24_sa", "x_lvl36_sa", "x_lvl36_fr", "x_lvl36_sku",
                       "x_ewm10", "x_ewm25", "x_ma3_ds", "x_ma6_ds")}
add(spec("g_all_mono", ALL10, mono=MONO))
# linear trees (smooth use of level features inside leaves)
add(spec("g_all_lin", ALL10, params=dict(linear_tree=True, linear_lambda=1.0)))

# capacity: one long fit scored at several boosting rounds (g_all features)
add(spec("r_all", ALL10, rounds=1200, iters=(400, 600, 800, 1000)))
add(spec("r_all_lr03", ALL10, rounds=1500, params=dict(learning_rate=0.03), iters=(600, 900, 1200)))
# second seeds of the three r2f learners (variance reduction)
add(spec("t_all_s99", ALL10, member="tw", params=dict(seed=99)), spec("b_all_s101", ALL10, member="twf2b", params=dict(seed=101)))

# training-origin design (step-1 superset): parity-shifted origins T-2, T-4, ... (contain T-12, same calendar month as
# the forecast origin) and every origin T-1, T-2, ...
add(spec("g_all_par", ALL10, step=1, origin_offsets=(1,)), spec("g_all_st1", ALL10, step=1))

add(spec("ga_life", ALL10 + ("life",)), spec("ga_anc", ALL10 + ("anc",)))

# parity-shifted training origins T-2, T-4, ... built directly (step-2 superset starting at T-2): the training set
# then contains origins in the forecast origin's calendar month (T-12, T-24, ...), which production never has
add(spec("t_all_p2", ALL10, member="tw", start=2), spec("g_all_p2", ALL10, start=2),
    spec("b_all_p2", ALL10, member="twf2b", start=2), spec("base_p2", (), start=2))
