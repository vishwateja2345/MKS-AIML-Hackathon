"""Experiment specs for scratch/gt_run.py (prefix gt). The final choice is copied into celeris/models/gt_gbm.SPECS."""
from celeris.models.gt_gbm import spec

ALL = ("lvl", "grp", "ds", "agg", "evp")


def minus(g):
    return tuple(x for x in ALL if x != g)


S = {
    "base": spec(),
    "f_all": spec(extra=ALL),
    # feature-group ablations (drop one group from f_all)
    "f_no_lvl": spec(extra=minus("lvl")),
    "f_no_grp": spec(extra=minus("grp")),
    "f_no_ds": spec(extra=minus("ds")),
    "f_no_agg": spec(extra=minus("agg")),
    "f_no_evp": spec(extra=minus("evp")),
    "nomacro": spec(drop=("md_*",)),
    # recency weighting / spacing on top of f_all
    "a_tau12": spec(extra=ALL, tau=12),
    "a_tau24": spec(extra=ALL, tau=24),
    "a_tau48": spec(extra=ALL, tau=48),
    "a_step1": spec(extra=ALL, step=1),
    "a_step3": spec(extra=ALL, step=3),
    "a_off01": spec(extra=ALL, step=2, offsets=(0, 1)),
    # loss
    "a_tw11": spec(extra=ALL, p_tweedie_variance_power=1.1),
    "a_tw135": spec(extra=ALL, p_tweedie_variance_power=1.35),
    "a_tw15": spec(extra=ALL, p_tweedie_variance_power=1.5),
    "a_pois": spec(extra=ALL, p_objective="poisson"),
    # capacity / regularisation
    "a_nl31": spec(extra=ALL, p_num_leaves=31),
    "a_nl127": spec(extra=ALL, p_num_leaves=127, p_min_data_in_leaf=200),
    "a_mdl300": spec(extra=ALL, p_min_data_in_leaf=300),
    "a_lr03": spec(extra=ALL, p_learning_rate=0.03, rounds=1000),
    "a_r900": spec(extra=ALL, rounds=900),
    "a_ff6": spec(extra=ALL, p_feature_fraction=0.6),
    # target clipping, horizon buckets, seed bagging
    "a_clip8": spec(extra=ALL, clip=8.0),
    "a_hb3": spec(extra=ALL, hbuckets=[(1, 6), (7, 12), (13, 19)]),
    "a_seed3": spec(extra=ALL, seeds=(7, 11, 23)),
}

S.update({
    "f_all_nomT": spec(extra=ALL, drop=("x_month_T",)),
    "f_all_nomacro": spec(extra=ALL, drop=("md_*",)),
})

ALLM = ALL + ("mdm",)
S.update({
    "f_mdm": spec(extra=ALLM),
    "f_mdm_nomd": spec(extra=ALLM, drop=("md_*",)),
})

# origin parity: with step 2 / offset 0 the training origins T-1, T-3, ... never share the parity of the forecast
# origin, so no (target calendar month, h) pair seen at prediction time occurs in training. offset 1 -> T-2, T-4, ...
S.update({
    "a_par": spec(extra=ALL, offsets=(1,)),
    "a_par_nomT": spec(extra=ALL, offsets=(1,), drop=("x_month_T",)),
    "a_bin63": spec(extra=ALL, p_max_bin=63),
})

S.update({
    "f_cust": spec(extra=ALL + ("cust",)),
})

# round sweeps from one long fit (scored at several iteration counts)
S.update({
    "r_lr05": spec(extra=ALL, rounds=1200, iters=(300, 450, 600, 900)),
    "r_lr03": spec(extra=ALL, p_learning_rate=0.03, rounds=1600, iters=(600, 800, 1000, 1300)),
    "r_nl127": spec(extra=ALL, p_num_leaves=127, p_min_data_in_leaf=200, rounds=1000, iters=(300, 450, 600, 800)),
    "r_nl31": spec(extra=ALL, p_num_leaves=31, p_min_data_in_leaf=100, rounds=1500, iters=(600, 900, 1200)),
})

# single-model variants for offline averaging (seeds / origin offsets) and weighting
S.update({
    "f_all_s11": spec(extra=ALL, seeds=(11,)),
    "f_all_s23": spec(extra=ALL, seeds=(23,)),
    "a_wp0": spec(extra=ALL, wpow=0.0),
    "a_wp1": spec(extra=ALL, wpow=1.0),
})

S.update({
    "f_ev0": spec(extra=ALL + ("ev0",)),
})

S.update({
    "f_evs": spec(extra=ALL, drop=("x_ev_lr",)),                     # signed EV path only (no global time proxy)
    "f_ev0s": spec(extra=ALL + ("ev0",), drop=("x_ev_lr", "x_ev0_lr", "x_ev0_d")),
})
