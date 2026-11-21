"""Stage 4 - benchmark and machine-learning forecasters (all strictly as-of the origin T0).

* baselines: seasonal naive, 12-month moving average
* intermittent-demand methods: Croston, SBA (Syntetos-Boylan), TSB (Teunter-Syntetos-Babai)
* global ML model: one gradient-boosted tree model for all series, direct multi-horizon
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from . import config as C
from . import structure as ST


def seasonal_naive(D: np.ndarray, T0: int, H: int) -> np.ndarray:
    S = D.shape[0]
    F = np.full((S, H), np.nan)
    with np.errstate(all="ignore"):
        fb = np.nanmean(D[:, max(0, T0 - 12):T0], axis=1)
    for h in range(H):
        src = T0 + h - 12
        while src >= T0:
            src -= 12
        v = D[:, src] if src >= 0 else np.full(S, np.nan)
        if src - 12 >= 0:
            v = np.where(np.isnan(v), D[:, src - 12], v)
        F[:, h] = np.where(np.isnan(v), fb, v)
    return F


def moving_average(D: np.ndarray, T0: int, H: int, n: int = 12) -> np.ndarray:
    with np.errstate(all="ignore"):
        m = np.nanmean(D[:, max(0, T0 - n):T0], axis=1)
    return np.repeat(m[:, None], H, axis=1)


def croston(D: np.ndarray, T0: int, H: int, variant: str = "sba", alpha: float = 0.1, beta: float = 0.1) -> np.ndarray:
    """Croston family, vectorised over series. Flat forecast of the demand rate."""
    S = D.shape[0]
    z = np.full(S, np.nan)          # smoothed demand size
    p = np.full(S, np.nan)          # smoothed inter-demand interval
    q = np.ones(S)                  # periods since last demand
    pr = np.full(S, np.nan)         # TSB demand probability
    for t in range(T0):
        v = D[:, t]
        obs = ~np.isnan(v)
        dem = obs & (v > 0)
        init = dem & np.isnan(z)
        z = np.where(init, v, np.where(dem, z + alpha * (v - z), z))
        p = np.where(init, q, np.where(dem, p + alpha * (q - p), p))
        pr = np.where(obs & np.isnan(pr), dem.astype(float), np.where(obs, pr + beta * (dem - pr), pr))
        q = np.where(dem, 1.0, np.where(obs, q + 1, q))
    if variant == "tsb":
        f = pr * z
    else:
        f = z / p
        if variant == "sba":
            f = f * (1 - alpha / 2)
    return np.repeat(np.nan_to_num(f)[:, None], H, axis=1)


def intermittency_class(D: np.ndarray, first: np.ndarray, T0: int) -> pd.DataFrame:
    """Syntetos-Boylan classification from ADI (average inter-demand interval) and CV^2 of demand sizes."""
    S = D.shape[0]
    rows = []
    for i in range(S):
        v = D[i, max(first[i], T0 - 36):T0]
        v = v[~np.isnan(v)]
        nz = v[v > 0]
        if len(v) < 6 or len(nz) < 2:
            rows.append((np.nan, np.nan, "Insufficient history" if len(nz) > 0 else "No demand"))
            continue
        adi = len(v) / len(nz)
        cv2 = (nz.std() / nz.mean()) ** 2
        cls = ("Smooth" if adi < 1.32 and cv2 < 0.49 else "Erratic" if adi < 1.32 else
               "Intermittent" if cv2 < 0.49 else "Lumpy")
        rows.append((adi, cv2, cls))
    return pd.DataFrame(rows, columns=["adi", "cv2", "demand_class"])


# ----------------------------------------------------------------------------- global ML model
GBM_FEATURES = ["h", "month", "region", "family", "channel", "pt", "period", "nacc", "after_shut", "age", "to_eol",
                "log_lvl12", "r3_12", "r6_12", "r12_24", "zshare12", "cv12", "hol_dev",
                "d_nvo", "d_pmi", "d_util", "d_auto", "d_fuel", "d_ev", "d_inv"]
GBM_CATEG = ["region", "family", "channel", "pt"]


def _struct_asof(pn, T0):
    """Order pattern as of T0 (cycle, shutdown months) - a light version of the structural detection."""
    D = pn.D[:, :T0]
    first = pn.keys["first"].values
    pat, _ = ST.detect_patterns(D, T0, first)
    off = ST.off_matrix(pat, C.T_ALL)
    run = ST.trailing_zero_run(D, T0)
    N = ~np.isnan(D)
    Z = D == 0
    tt = np.arange(T0)
    shut = np.zeros((pn.S, 12), bool)
    lo = np.maximum(first, T0 - 40)
    for m in range(12):
        cols = np.flatnonzero(tt % 12 == m)
        if len(cols) == 0:
            continue
        ok = N[:, cols] & ~off[:, cols] & (cols[None, :] >= lo[:, None]) & (cols[None, :] < (T0 - run)[:, None])
        z = (Z[:, cols] & ok).sum(1)
        shut[:, m] = (z >= 2) & (z >= 0.6 * ok.sum(1))
    return pat, off, shut, run >= 6


def gbm_features(pn, T0: int, H: int, kappa: float = 0.5):
    """Feature matrix for every (series, horizon) pair as of origin T0. Returns (X frame, scale, keep mask)."""
    k = pn.keys
    S = pn.S
    D = pn.D[:, :T0]
    pat, off, shut, dead = _struct_asof(pn, T0)
    nacc_all = ST.accumulate(np.ones((S, C.T_ALL)), off, shut, kappa, np.zeros(S, int))
    with np.errstate(all="ignore"):
        def lat(n):
            sub, na = D[:, max(0, T0 - n):T0], nacc_all[:, max(0, T0 - n):T0]
            ok = ~np.isnan(sub)
            den = np.where(ok, np.where(na > 0, na, 0), 0).sum(1)
            num = np.where(ok, sub, 0).sum(1)
            return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        l3, l6, l12, l24 = lat(3), lat(6), lat(12), lat(24)
        sub = D[:, max(0, T0 - 12):T0]
        zs = np.nanmean(sub == 0, axis=1)
        posv = np.where(sub > 0, sub, np.nan)
        cv = np.nanstd(posv, axis=1) / np.nanmean(posv, axis=1)
    l12 = np.where(np.isfinite(l12), l12, l6)
    Xm = pn.macro.set_index("Date")

    def ref(col):                       # mean of the indicator over the 12 months before the origin
        return Xm[col].values[max(0, T0 - 12):T0].mean()

    start = k["start"].values
    eol = k["eol_t"].values
    reg = k["Region"].map({r: i for i, r in enumerate(C.REGIONS)}).values
    fam = k["fam"].map({f: i for i, f in enumerate(sorted(k["fam"].unique()))}).values
    chn = k["channel"].map({c: i for i, c in enumerate(C.CHANNELS)}).values
    ptc = k["pt"].map({"Universal": 0, "ICE": 1, "EV": 2}).values
    period = np.array([ST.PATTERNS[i][0] for i in pat])
    hol = np.zeros((6, C.T_ALL))
    hol[C.REGIONS.index("Asia Pacific")] = ST.holiday_share(pn.events, "Asia Pacific", "Lunar New Year")
    hol[C.REGIONS.index("Middle East & Africa")] = ST.holiday_share(pn.events, "Middle East & Africa", "Ramadan")
    frames = []
    for h in range(H):
        t = T0 + h
        if t >= C.T_ALL:
            break
        prev_shut = shut[:, (t - 1) % 12] & ~off[:, t - 1]
        f = dict(sid=np.arange(S), h=np.full(S, h + 1), month=np.full(S, t % 12 + 1), region=reg, family=fam,
                 channel=chn, pt=ptc, period=period, nacc=nacc_all[:, t], after_shut=prev_shut.astype(int),
                 age=np.clip(t - start, 0, 48), to_eol=np.clip(eol - t, -1, 12),
                 log_lvl12=np.log(np.maximum(l12, 0.1)), r3_12=l3 / l12, r6_12=l6 / l12, r12_24=l12 / l24,
                 zshare12=zs, cv12=cv, hol_dev=hol[reg, t] - hol[reg, t - 12],
                 d_nvo=Xm["New_Vehicle_Orders_Index"].values[t - 3] - ref("New_Vehicle_Orders_Index"),
                 d_pmi=Xm["ISM_Manufacturing_PMI"].values[t - 2] - ref("ISM_Manufacturing_PMI"),
                 d_util=Xm["Industrial_Util_Rate_Pct"].values[t - 1] - ref("Industrial_Util_Rate_Pct"),
                 d_auto=Xm["Auto_Production_YoY_Pct"].values[t - 2] - ref("Auto_Production_YoY_Pct"),
                 d_fuel=Xm["Fuel_Price_Index"].values[t - 2] - ref("Fuel_Price_Index"),
                 d_ev=Xm["EV_Adoption_Index"].values[t] - ref("EV_Adoption_Index"),
                 d_inv=Xm["Vehicle_Inventory_Days"].values[t] - ref("Vehicle_Inventory_Days"))
        fr = pd.DataFrame(f)
        fr["t"] = t
        frames.append(fr)
    X = pd.concat(frames, ignore_index=True)
    X["scale"] = np.tile(l12, len(frames)) * X["nacc"].values
    X["dead"] = np.tile(dead, len(frames))
    X["usable"] = np.tile((k["first"].values <= T0 - 6) & np.isfinite(l12) & (l12 > 0), len(frames))
    return X


def gbm_fit_predict(pn, T0: int, H: int, origin_step: int = 3, max_iter: int = 160, seed: int = 7):
    """Train one model on all (series, origin, horizon) triples whose target lies before T0, then predict.
    Target = demand / (latent monthly level x accumulated months), i.e. the model learns seasonality, drivers,
    life-cycle and momentum as multiplicative corrections; off-cycle months are forced to zero."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    parts = []
    for o in range(24, T0, origin_step):
        X = gbm_features(pn, o, H)
        X = X[(X["t"] < T0) & X["usable"] & ~X["dead"] & (X["nacc"] > 0)]
        y = pn.D[X["sid"].values, X["t"].values]
        okc = ~np.isnan(y)
        X = X[okc].copy()
        X["y"] = y[okc] / X["scale"]
        parts.append(X)
    tr = pd.concat(parts, ignore_index=True)
    tr = tr[np.isfinite(tr["y"])]
    tr["y"] = tr["y"].clip(upper=4.0)                      # one-off bulk orders must not drive the fit
    model = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.08, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=seed,
                                          categorical_features=[GBM_FEATURES.index(c) for c in GBM_CATEG])
    model.fit(tr[GBM_FEATURES].values, tr["y"].values, sample_weight=np.sqrt(tr["scale"].values))
    Xp = gbm_features(pn, T0, H)
    pred = model.predict(Xp[GBM_FEATURES].values) * Xp["scale"].values
    pred = np.where((Xp["nacc"].values > 0) & ~Xp["dead"].values, np.maximum(pred, 0), 0.0)
    pred = np.where(Xp["usable"].values | Xp["dead"].values, pred, np.nan)
    F = np.full((pn.S, H), np.nan)
    F[Xp["sid"].values, Xp["h"].values - 1] = pred
    return F, model, len(tr)
