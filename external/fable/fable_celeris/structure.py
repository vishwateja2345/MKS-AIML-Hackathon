"""Stage 3/4 - the structural demand model (the 'better model').

Demand of a SKU-region series is decomposed multiplicatively:

    latent(s, t) = level_s x S_region[r, month] x S_family[f, month] x Holiday[r, t] x G[f, t]
                   x EV[powertrain, t] x Ramp[age] x PhaseOut[months to EOL] x Event[s, t]

and the *order* a customer places in month t is the latent demand accumulated since its previous order
(order cycle: monthly / every 2nd / quarterly / 2-of-3; plus the series' recurring shutdown months).

Everything is estimated from data strictly before the forecast origin ``T0`` so the same code serves the
rolling-origin backtest and the final forecast.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from . import config as C
from .panel import Panel, current_customer, event_scope
from .cleaning import holiday_share

PATTERNS = [(1, (1,)), (2, (1, 0)), (2, (0, 1)), (3, (1, 0, 0)), (3, (0, 1, 0)), (3, (0, 0, 1)),
            (3, (1, 1, 0)), (3, (1, 0, 1)), (3, (0, 1, 1))]
PATTERN_NAME = ["Monthly", "Bi-monthly", "Bi-monthly", "Quarterly", "Quarterly", "Quarterly",
                "2 of 3 months", "2 of 3 months", "2 of 3 months"]
_PEN = np.array([0, .3, .3, .6, .6, .6, .45, .45, .45])
MACRO_CAND = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "New_Vehicle_Orders_Index",
              "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "Vehicle_Inventory_Days"]
MAX_LAG = 6
# economic sign restrictions: orders / activity indicators lift demand, fuel cost and dealer inventory depress it
MACRO_SIGN = {"ISM_Manufacturing_PMI": 1, "Auto_Production_YoY_Pct": 1, "New_Vehicle_Orders_Index": 1,
              "Industrial_Util_Rate_Pct": 1, "Fuel_Price_Index": -1, "Vehicle_Inventory_Days": -1}


@dataclass
class Fit:
    T0: int
    S_reg: np.ndarray = None       # 6 x 12
    S_fam: np.ndarray = None       # F x 12
    G: np.ndarray = None           # F x T_ALL (history: estimated, future: macro forecast), seasonally adjusted
    G_hist_raw: np.ndarray = None  # F x T0, incl. family seasonality
    theta: np.ndarray = None       # 6, moving-holiday elasticities
    hdev: np.ndarray = None        # 6 x T_ALL holiday-share deviation from the calendar-month norm
    kappa: float = 0.55
    gamma: dict = field(default_factory=dict)
    ramp: np.ndarray = None        # multiplier by age 0..17 (1 afterwards)
    phase_out: np.ndarray = None   # multiplier by months-to-EOL 0..5
    event_mult: np.ndarray = None  # S x T_ALL multiplier for planned future events
    base: np.ndarray = None        # S x T_ALL latent shape (everything except the level)
    shape: np.ndarray = None       # S x T_ALL expected order shape (cycle + shutdown accumulation)
    level: np.ndarray = None       # S
    pat: np.ndarray = None         # S pattern index
    off: np.ndarray = None         # S x T_ALL expected off-month by order cycle
    shut: np.ndarray = None        # S x 12 recurring shutdown months
    dead: np.ndarray = None        # S lost account
    regime: np.ndarray = None      # S start of the current regime (level window start)
    regime_why: list = None
    special: np.ndarray = None     # S x T_HIST cells distorted by one-off events
    bulk: np.ndarray = None        # S x T_HIST one-off bulk orders
    drivers: list = None           # per family: selected indicator(s), lag, beta
    diag: dict = field(default_factory=dict)
    fams: list = None


# ----------------------------------------------------------------------------- helpers
def special_cells(pn: Panel, T0: int) -> np.ndarray:
    """Series-months hit by one-off calendar events (lockdowns, strike, shipping disruption, pre-buy after a
    price announcement). They are real, so they stay in the history, but they are excluded from estimation."""
    sp = np.zeros((pn.S, C.T_HIST), bool)
    for ev in pn.events.itertuples():
        a = C.ym_to_t(ev.start_month)
        if a >= T0:
            continue
        b = C.ym_to_t(ev.end_month) if ev.end_month else None
        typ = ev.Event_Type
        if typ == "Disruption":
            lo, hi = a, b
        elif typ == "Logistics":
            lo, hi = a, b + 1                       # dip, then the delayed shipments arrive
        elif typ == "Announcement":
            lo, hi = a, a + 3                       # early buying, then pay-back
        elif typ == "Customer Event" and b is not None:
            lo, hi = a, b
        else:
            continue
        rows = event_scope(pn, ev)
        if typ == "Logistics" and "Europe and MEA" in ev.Description:
            rows = rows & pn.keys["Region"].isin(["Europe", "Middle East & Africa"]).values
        sp[np.ix_(rows, np.arange(max(lo, 0), min(hi, C.T_HIST - 1) + 1))] = True
    return sp


def detect_patterns(D: np.ndarray, T0: int, first: np.ndarray):
    """Order cycle per series from the trailing 24 months (12 if the cycle changed recently)."""
    S = D.shape[0]

    def best(W):
        a = max(0, T0 - W)
        tt = np.arange(a, T0)
        sub = D[:, a:T0]
        N = ~np.isnan(sub) & (tt[None, :] >= first[:, None])
        Z = sub == 0
        mm = np.empty((len(PATTERNS), S))
        for i, (p, mask) in enumerate(PATTERNS):
            on = np.array(mask, bool)[tt % p]
            mm[i] = (N & (Z == on[None, :])).sum(1)
        k = (mm + _PEN[:, None]).argmin(0)
        return k, mm[k, np.arange(S)], N.sum(1)

    k24, m24, n24 = best(24)
    k12, m12, n12 = best(12)
    use12 = (k12 != k24) & (m12 <= 1) & (n12 >= 10)
    pat = np.where(use12, k12, k24)
    return pat, use12


def off_matrix(pat: np.ndarray, T: int) -> np.ndarray:
    off = np.zeros((len(pat), T), bool)
    tt = np.arange(T)
    for i, (p, mask) in enumerate(PATTERNS):
        rows = pat == i
        if rows.any():
            off[rows] = ~np.array(mask, bool)[tt % p][None, :]
    return off


def trailing_zero_run(D: np.ndarray, T0: int) -> np.ndarray:
    run = np.zeros(D.shape[0], int)
    for t in range(T0):
        v = D[:, t]
        run = np.where(np.isnan(v), run, np.where(v == 0, run + 1, 0))
    return run


def accumulate(base: np.ndarray, off: np.ndarray, shut: np.ndarray, kappa: float, start: np.ndarray) -> np.ndarray:
    """Expected order shape: on-months receive their own latent demand plus what accumulated over skipped months
    (cycle off-months fully, shutdown months at rate kappa)."""
    S, T = base.shape
    shape = np.zeros((S, T))
    acc = np.zeros(S)
    for t in range(T):
        sh = shut[:, t % 12]
        on = ~off[:, t] & ~sh
        live = t >= start
        shape[:, t] = np.where(on & live, base[:, t] + acc, 0.0)
        carry = np.where(off[:, t], 1.0, kappa) * base[:, t]
        acc = np.where(on | ~live, 0.0, acc + carry)
    return shape


def deaggregate(row: np.ndarray) -> np.ndarray:
    """Order history -> latent monthly demand: each order is spread evenly over the zero months before it."""
    out = row.astype(float).copy()
    run = []
    for t, v in enumerate(row):
        if np.isnan(v):
            run = []
        elif v == 0:
            run.append(t)
        else:
            if run and len(run) <= 5:
                out[run + [t]] = v / (len(run) + 1)
            run = []
    return out


def _interp_log(G: np.ndarray, ok: np.ndarray) -> np.ndarray:
    out = G.copy()
    x = np.arange(G.shape[1])
    for f in range(G.shape[0]):
        g = ok[f] & np.isfinite(G[f]) & (G[f] > 0)
        if g.sum() >= 2:
            out[f] = np.exp(np.interp(x, x[g], np.log(G[f, g])))
        else:
            out[f] = 1.0
    return out


# ----------------------------------------------------------------------------- estimation
def fit_structure(pn: Panel, T0: int, use_macro: bool = True, half_life: float = 24.0, window: int = 48,
                  shrink: float = 0.0, verbose: bool = False) -> Fit:
    k = pn.keys
    S = pn.S
    D = pn.D[:, :T0]
    tt = np.arange(T0)
    m_of = np.arange(C.T_ALL) % 12
    fams = sorted(k["fam"].unique())
    Fi = k["fam"].map({f: i for i, f in enumerate(fams)}).values
    Ri = k["Region"].map({r: i for i, r in enumerate(C.REGIONS)}).values
    pt = k["pt"].to_numpy(dtype=object)
    start = k["start"].values
    first = k["first"].values
    fit = Fit(T0=T0, fams=fams)
    N = ~np.isnan(D)
    exists = first < T0

    special = special_cells(pn, T0)
    fit.special = special
    pos = np.where(D > 0, D, np.nan)
    with np.errstate(all="ignore"):
        med = np.nanmedian(pos, axis=1)
    nobs = N.sum(1)
    zshare = np.where(nobs > 0, (D == 0).sum(1) / np.maximum(nobs, 1), 1.0)
    mono = exists & (zshare < 0.15) & (nobs >= 18)
    age = np.arange(C.T_ALL)[None, :] - start[:, None]
    mature = age[:, :T0] >= 18
    prev_pos = np.zeros_like(N)
    prev_pos[:, 1:] = D[:, :-1] > 0
    regular = (D > 0) & prev_pos & ~special[:, :T0] & (D <= 4 * med[:, None])

    # ---- moving holidays: deviation of the holiday's share of the month from its calendar-month norm
    hol = np.zeros((6, C.T_ALL))
    hol[C.REGIONS.index("Asia Pacific")] = holiday_share(pn.events, "Asia Pacific", "Lunar New Year")
    hol[C.REGIONS.index("Middle East & Africa")] = holiday_share(pn.events, "Middle East & Africa", "Ramadan")
    hdev = np.zeros_like(hol)
    for r in range(6):
        lo = 36 if C.REGIONS[r] == "Middle East & Africa" else 0     # region opened 2022-01
        for m in range(12):
            sel = (m_of == m)
            hist = sel & (np.arange(C.T_ALL) < T0) & (np.arange(C.T_ALL) >= lo)
            norm = hol[r, hist].mean() if hist.any() else 0.0
            hdev[r, sel] = hol[r, sel] - norm
    fit.hdev = hdev
    theta = np.zeros(6)

    # ---- iterative proportional fitting on regular orders of always-monthly, mature, universal-powertrain series
    est = mono & (pt == "Universal")
    W = (regular & mature & est[:, None]).astype(float)
    num = np.where(W > 0, D, 0.0)
    b0 = np.where(W.sum(1) > 0, num.sum(1) / np.maximum(W.sum(1), 1), 1.0)
    nF = len(fams)
    G = np.ones((nF, T0))
    Sreg = np.ones((6, 12))
    Gok = np.zeros((nF, T0), bool)
    for it in range(14):
        Hf = np.exp(theta[:, None] * hdev[:, :T0])
        pre = b0[:, None] * Sreg[Ri][:, m_of[:T0]] * Hf[Ri] * W
        for f in range(nF):
            rows = Fi == f
            den = pre[rows].sum(0)
            Gok[f] = den > 0
            G[f] = np.where(den > 0, num[rows].sum(0) / np.maximum(den, 1e-9), np.nan)
        G = _interp_log(G, Gok)
        pre = b0[:, None] * Hf[Ri] * G[Fi] * W
        for r in range(6):
            rows = Ri == r
            for m in range(12):
                cols = m_of[:T0] == m
                den = pre[rows][:, cols].sum()
                if den > 0:
                    Sreg[r, m] = num[rows][:, cols].sum() / den
        Sreg /= Sreg.mean(1, keepdims=True)
        den = (Sreg[Ri][:, m_of[:T0]] * Hf[Ri] * G[Fi] * W).sum(1)
        b0 = np.where(den > 0, num.sum(1) / np.maximum(den, 1e-9), b0)
        if it in (5, 9):          # moving-holiday elasticity from region-month residuals
            fitted = b0[:, None] * Sreg[Ri][:, m_of[:T0]] * G[Fi] * W
            for r in range(6):
                if not np.any(hdev[r, :T0] != 0):
                    continue
                rows = Ri == r
                a_, f_ = num[rows].sum(0), fitted[rows].sum(0)
                okc = (f_ > 0) & (a_ > 0) & (np.abs(hdev[r, :T0]) > 1e-9)
                if okc.sum() >= 4:
                    x, y = hdev[r, :T0][okc], np.log(a_[okc] / f_[okc])
                    theta[r] = float(np.clip((x * y).sum() / (x * x).sum(), -0.6, 0.0))
    sc = G[:, max(0, T0 - 24):T0].mean(1)
    G /= sc[:, None]
    fit.S_reg, fit.theta = Sreg, theta
    fit.G_hist_raw = G.copy()

    # ---- family seasonality on top of the regional calendar (classical ratio-to-moving-average)
    logG = np.log(G)
    kern = np.r_[0.5, np.ones(11), 0.5] / 12.0
    Sfam = np.zeros((nF, 12))
    if T0 >= 40:
        for f in range(nF):
            trend = np.convolve(logG[f], kern, mode="valid")          # centred on t = 6 .. T0-7
            ratio = logG[f, 6:T0 - 6] - trend
            tm = np.arange(6, T0 - 6)
            use = Gok[f, 6:T0 - 6] & ~((tm >= 12) & (tm <= 23))        # skip the 2020 lockdown year
            for m in range(12):
                sel = use & (tm % 12 == m)
                if sel.sum() >= 2:
                    Sfam[f, m] = ratio[sel].mean()
            Sfam[f] -= Sfam[f].mean()
    fit.S_fam = np.exp(Sfam)
    Gsa = G / fit.S_fam[:, m_of[:T0]]

    # ---- macro drivers of the seasonally adjusted family index (chosen by rolling-origin validation)
    X = pn.macro.set_index("Date")
    Gfull = np.ones((nF, C.T_ALL))
    Gfull[:, :T0] = Gsa
    drivers = []
    for f in range(nF):
        y = np.log(Gsa[f])
        pred, info = g_forecast(y, Gok[f], X, T0, use_macro)
        info["family"] = fams[f]
        drivers.append(info)
        Gfull[f, T0:] = np.exp(pred)
    fit.G, fit.drivers = Gfull, drivers

    # ---- powertrain transition: ICE / EV demand relative to universal parts as a function of EV adoption
    ev = X["EV_Adoption_Index"].values
    ev_ref = ev[T0 - 1]
    Hf_all = np.exp(theta[:, None] * hdev)
    seas = Sreg[Ri][:, m_of] * fit.S_fam[Fi][:, m_of] * Hf_all[Ri]
    core = seas * Gfull[Fi]
    gamma = {}
    for cls in ("ICE", "EV"):
        rows = mono & (pt == cls)
        w = regular & mature & rows[:, None]
        if w.sum() < 200:
            gamma[cls] = 0.0
            continue
        with np.errstate(all="ignore"):
            yy = np.where(w, np.log(np.where(w, D, 1.0) / core[:, :T0]), 0.0)
        xx = np.where(w, ev[None, :T0], 0.0)
        n = np.maximum(w.sum(1, keepdims=True), 1)
        yc = np.where(w, yy - yy.sum(1, keepdims=True) / n, 0.0)
        xc = np.where(w, xx - xx.sum(1, keepdims=True) / n, 0.0)
        gamma[cls] = float(np.clip((xc * yc).sum() / max((xc * xc).sum(), 1e-9), -0.06, 0.06))
    fit.gamma = gamma
    evm = np.ones((S, C.T_ALL))
    for cls, g in gamma.items():
        evm[pt == cls] = np.exp(g * (ev[None, :] - ev_ref))
    core = core * evm

    # ---- launch ramp by age (series that started after 2019-03 and have 30+ months of history)
    late = mono & (start >= 3) & (start <= T0 - 30)
    ramp = np.ones(18)
    if late.sum() >= 15:
        okc = N & ~special[:, :T0] & (D <= 4 * med[:, None])
        mat = okc & mature & late[:, None]
        lvl = np.where(mat, D, 0).sum(1) / np.maximum((core[:, :T0] * mat).sum(1), 1e-9)
        for a in range(18):
            ti = start + a
            rows = late & (ti < T0)
            idx = np.flatnonzero(rows)
            sel = okc[idx, ti[idx]]
            if sel.sum() >= 10:
                ramp[a] = D[idx, ti[idx]][sel].sum() / (lvl[idx] * core[idx, ti[idx]])[sel].sum()
        ramp = np.minimum(1.0, np.maximum.accumulate(ramp))
    fit.ramp = ramp
    rampm = np.where(age < 18, ramp[np.clip(age, 0, 17)], 1.0)
    rampm = np.where(age < 0, 0.0, rampm)

    # ---- phase-out before end-of-life (from SKUs already discontinued at the origin)
    eol = k["eol_t"].values
    done = exists & (eol < T0) & (eol >= 30)
    if done.sum() >= 8:
        idx = np.flatnonzero(done)
        A = np.vstack([deaggregate(D[i]) for i in idx])                # orders spread back over their cycle
        cr = core[idx, :T0] * rampm[idx, :T0]
        ti = np.arange(T0)[None, :]
        okc = ~np.isnan(A) & ~special[idx, :T0]
        e_ = eol[idx]
        pre = okc & (ti >= e_[:, None] - 24) & (ti <= e_[:, None] - 9)
        lvl = np.where(pre, A, 0).sum(1) / np.maximum((cr * pre).sum(1), 1e-9)
        est_po = []
        for j in range(8):
            te_ = e_ - j
            rr = np.arange(len(idx))
            sel = okc[rr, te_] & (lvl > 0)
            est_po.append(A[rr, te_][sel].sum() / max((lvl * cr[rr, te_])[sel].sum(), 1e-9) if sel.sum() >= 8 else np.nan)
        est_po = np.array(est_po)
        g = np.isfinite(est_po)
        if g.sum() >= 5:                       # straight line through the measured ratios (smooths noise)
            sl, ic = np.polyfit(np.arange(8)[g], est_po[g], 1)
            po = np.clip(ic + max(sl, 0.0) * np.arange(8), 0.05, 1.0)
        fit.diag["phase_out_raw"] = est_po
    else:
        po = np.clip(0.30 + 0.10 * np.arange(8), 0.05, 1.0)            # prior when no analog exists yet
    fit.phase_out = po
    to_eol = eol[:, None] - np.arange(C.T_ALL)[None, :]
    pom = np.where((to_eol >= 0) & (to_eol <= 7), po[np.clip(to_eol, 0, 7)], 1.0)
    pom = np.where(to_eol < 0, 0.0, pom)

    # ---- one-off calendar events still to come: effect taken from the measured effect of past events of the type
    evmult = np.ones((S, C.T_ALL))
    fit.diag["event_effects"] = {}
    base_noev = core * rampm * pom

    # ---- order cycle, shutdown months, lost accounts
    pat, changed = detect_patterns(D, T0, first)
    off = off_matrix(pat, C.T_ALL)
    run = trailing_zero_run(D, T0)
    dead = exists & (run >= 6)
    cur, since = current_customer(pn, T0)
    regime = np.maximum(first, since)
    why = [("customer switch" if since[i] > first[i] else "") for i in range(S)]
    for evr in pn.events.itertuples():                                   # permanent customer events = new regime
        if evr.Event_Type == "Customer Event" and not evr.end_month and C.ym_to_t(evr.start_month) < T0 - 3:
            rows = event_scope(pn, evr)
            a = C.ym_to_t(evr.start_month)
            for i in np.flatnonzero(rows & (regime < a)):
                regime[i] = a
                why[i] = "capacity step"
    # cycle change: last block of months where the current pattern does not fit
    Z = D == 0
    mis = N & (Z == ~off[:, :T0])
    csum = np.cumsum(mis, axis=1)
    roll = csum.copy()
    roll[:, 6:] = csum[:, 6:] - csum[:, :-6]
    brk = np.zeros(S, int)
    cand = (roll >= 4) & (tt[None, :] < T0 - 6)
    has = cand.any(1)
    brk[has] = T0 - 1 - np.argmax(cand[has][:, ::-1], axis=1) + 1
    for i in np.flatnonzero(has & (brk > regime) & (pat > 0) | (has & changed & (brk > regime))):
        regime[i] = brk[i]
        why[i] = "order-cycle change"
    # recurring shutdown months: zero in >= 2 of the last occurrences of an expected order month
    shut = np.zeros((S, 12), bool)
    lo = np.maximum(regime, T0 - 40)
    for m in range(12):
        cols = np.flatnonzero((tt % 12 == m))
        if len(cols) == 0:
            continue
        sub_ok = N[:, cols] & ~off[:, cols] & (cols[None, :] >= lo[:, None]) & (cols[None, :] < (T0 - run)[:, None])
        z = (Z[:, cols] & sub_ok).sum(1)
        n = sub_ok.sum(1)
        shut[:, m] = (z >= 2) & (z >= 0.6 * n)
    fit.pat, fit.off, fit.shut, fit.dead = pat, off, shut, dead

    # ---- carry-over after a skipped (shutdown) month
    single = mono[:, None] & (D > 0) & ~special[:, :T0] & (D <= 4 * med[:, None]) & (tt[None, :] >= max(2, T0 - 60))
    single[:, 2:] &= (D[:, 1:-1] == 0) & (D[:, :-2] > 0)
    single[:, :2] = False
    bm = np.where(regular & mature, D, 0).sum(1) / np.maximum((core[:, :T0] * (regular & mature)).sum(1), 1e-9)
    prevb = np.zeros_like(D)
    prevb[:, 1:] = core[:, :T0 - 1]
    if single.sum() >= 200:
        kap = (np.where(single, D - bm[:, None] * core[:, :T0], 0).sum()
               / max((bm[:, None] * prevb * single).sum(), 1e-9))
        fit.kappa = float(np.clip(kap, 0.2, 1.0))

    # ---- levels: ratio of totals over the current regime, exponentially weighted, robust to bulk orders
    def levels(base):
        shape = accumulate(base, off, shut, fit.kappa, np.zeros(S, int))
        sh = shape[:, :T0]
        valid = N & ~special[:, :T0] & (tt[None, :] >= regime[:, None]) & (tt[None, :] >= T0 - window)
        wts = 0.5 ** ((T0 - 1 - tt) / half_life)[None, :] * valid
        on = valid & (sh > 0)
        Dz = np.nan_to_num(D)
        bulk = np.zeros_like(on)
        for _ in range(2):          # one-off bulk order: > 3.5x expected and > 6 sd above it (count + 33% noise)
            wb = wts * ~bulk
            b1 = (wb * Dz).sum(1) / np.maximum((wb * sh).sum(1), 1e-9)
            e1 = b1[:, None] * sh
            bulk = on & (D > 3.5 * e1) & (D > e1 + 6 * np.sqrt(e1 + 0.11 * e1 ** 2))
        w2 = wts * ~bulk
        b = np.where((w2 * sh).sum(1) > 0, (w2 * np.nan_to_num(D)).sum(1) / np.maximum((w2 * sh).sum(1), 1e-9), np.nan)
        neff = (w2 * (sh > 0)).sum(1)
        return shape, b, bulk, neff, on

    base = base_noev * evmult
    shape, b, bulk, neff, on = levels(base)

    # structural level shift inside the regime (two-window likelihood-ratio style test on the cumulative sums)
    sh = shape[:, :T0]
    v = N & ~special[:, :T0] & ~bulk & (tt[None, :] >= regime[:, None])
    cd = np.cumsum(np.where(v, D, 0), axis=1)
    cs = np.cumsum(np.where(v, sh, 0), axis=1)
    cn = np.cumsum(v & (sh > 0), axis=1)
    tot_d, tot_s, tot_n = cd[:, -1:], cs[:, -1:], cn[:, -1:]
    with np.errstate(all="ignore"):
        after = (tot_d - cd) / (tot_s - cs)
        before = cd / cs
        n1, n2 = tot_n - cn, cn
        zstat = np.log(after / before) / (0.36 * np.sqrt(1.0 / np.maximum(n1, 1) + 1.0 / np.maximum(n2, 1)))
        lr = np.log(after / before)
    big = np.isfinite(lr) & (np.abs(lr) > np.log(1.38))                 # only material shifts (+38% / -28%)
    zstat = np.where((n1 >= 4) & (n2 >= 6) & np.isfinite(zstat) & big, zstat, 0.0)
    cbest = np.abs(zstat).argmax(1)
    zbest = zstat[np.arange(S), cbest]
    shifted = (np.abs(zbest) > 3.5) & ~dead
    fit.diag["level_shift"] = {int(i): (int(cbest[i] + 1), float(np.exp(zbest[i] * 0.36 * np.sqrt(
        1.0 / max(n1[i, cbest[i]], 1) + 1.0 / max(n2[i, cbest[i]], 1))))) for i in np.flatnonzero(shifted & exists)}
    for i in np.flatnonzero(shifted & exists & ~dead):
        regime[i] = cbest[i] + 1
        why[i] = "level shift"
    if shifted.any():
        shape, b, bulk, neff, on = levels(base)

    # shrink thin histories towards the typical level of the family-region (also the prior for new launches)
    grp = pd.DataFrame({"f": Fi, "r": Ri, "b": np.where(exists & ~dead & (neff >= 12), b, np.nan)})
    gmed = grp.groupby(["f", "r"])["b"].transform("median").values
    fmed = grp.groupby("f")["b"].transform("median").values
    prior = np.where(np.isfinite(gmed), gmed, fmed)
    k0 = 2.0
    b = np.where(np.isfinite(b), (b * neff + prior * k0) / (neff + k0) * np.where(neff < 6, 1.0, 0) +
                 b * np.where(neff >= 6, 1.0, 0), prior)
    fit.diag["prior_level"] = prior
    # levels regress towards the typical level of their family-region over a 19-month horizon (measured in the
    # backtest: high-volume series were over-, low-volume series under-forecast) -> mild geometric shrinkage
    if shrink > 0:
        with np.errstate(all="ignore"):
            adj = np.where((b > 0) & (prior > 0), (prior / b) ** shrink, 1.0)
        b = b * np.where(np.isfinite(adj), adj, 1.0)

    # ---- new launches with no history: level from the predecessor's standing in its family-region (Replaces_SKU)
    with np.errstate(all="ignore"):
        eff = np.where(exists & ~dead & (neff >= 12), np.log(b / prior), np.nan)
    sku_eff = pd.Series(eff).groupby(k["SKU_ID"].to_numpy(dtype=object)).mean()
    pred_of = k["replaces"].to_numpy(dtype=object)
    lam = _successor_slope(k, sku_eff, exists)
    fit.diag["successor_lambda"] = lam
    newrows = np.flatnonzero(~exists)
    for i in newrows:
        e = sku_eff.get(pred_of[i], np.nan) if isinstance(pred_of[i], str) else np.nan
        b[i] = prior[i] * (np.exp(lam * e) if np.isfinite(e) else 1.0)
    b = np.where(dead, 0.0, b)

    # ---- planned future customer events (e.g. a retooling shutdown): use the measured effect of past ones
    past_eff = []
    for evr in pn.events.itertuples():
        if evr.Event_Type != "Customer Event" or not evr.end_month:
            continue
        a, e_ = C.ym_to_t(evr.start_month), C.ym_to_t(evr.end_month)
        rows = event_scope(pn, evr)
        if e_ < T0:                                   # finished: measure it
            cols = np.arange(a, e_ + 1)
            okc = N[np.ix_(rows, cols)]
            exp_ = (b[rows, None] * shape[np.ix_(rows, cols)])
            if (exp_ * okc).sum() > 0:
                past_eff.append(float(np.where(okc, D[np.ix_(rows, cols)], 0).sum() / (exp_ * okc).sum()))
                fit.diag["event_effects"][evr.Event_ID] = past_eff[-1]
    eff_future = float(np.clip(np.mean(past_eff), 0.05, 1.0)) if past_eff else 0.25
    for evr in pn.events.itertuples():
        if evr.Event_Type == "Customer Event" and evr.end_month and C.ym_to_t(evr.start_month) >= T0 \
                and "lanned" in evr.Description:
            rows = event_scope(pn, evr)
            a, e_ = C.ym_to_t(evr.start_month), min(C.ym_to_t(evr.end_month), C.T_ALL - 1)
            evmult[np.ix_(rows, np.arange(a, e_ + 1))] = eff_future
            fit.diag["event_effects"][evr.Event_ID] = eff_future
    base = base_noev * evmult
    shape = accumulate(base, off, shut, fit.kappa, np.zeros(S, int))
    # one-off bulk orders cannot be predicted row by row; their average volume share is added pro rata so that
    # totals stay unbiased
    rec = (tt[None, :] >= T0 - 48) & N & exists[:, None]
    bulk_units = np.where(bulk & rec, D - b[:, None] * shape[:, :T0], 0).sum()
    fit.diag["bulk_uplift"] = float(np.clip(bulk_units / max(np.where(rec & ~bulk, D, 0).sum(), 1.0), 0.0, 0.03))
    b = b * (1 + fit.diag["bulk_uplift"])
    fit.event_mult, fit.base, fit.shape, fit.level = evmult, base, shape, b
    fit.regime, fit.regime_why, fit.bulk = regime, why, np.pad(bulk, ((0, 0), (0, C.T_HIST - T0)))
    fit.diag.update(neff=neff, mono=mono, b0=bm, changed=changed, zbest=zbest)
    return fit


def _lagged(x: np.ndarray, L: int) -> np.ndarray:
    out = np.empty(C.T_ALL)
    out[L:] = x[:C.T_ALL - L]
    out[:L] = x[0]
    return out


def _g_fit_predict(y, ok, X, o, cand, end):
    """Fit log family index on [o-48, o) and predict o .. end-1. cand = None (persistence) or (indicator, lag)."""
    tt = np.arange(o)
    tr = ok[:o] & (tt >= max(MAX_LAG, o - 48))
    tf = np.arange(o, end)
    if tr.sum() < 12:
        return np.zeros(len(tf)), None, 0.0
    if cand is None:
        lvl = y[:o][tr][-12:].mean()
        last = y[:o][tr][-3:].mean() - lvl
        return lvl + last * 0.75 ** (tf - o + 1), None, 0.0
    c, L = cand
    A = np.column_stack([np.ones(C.T_ALL), _lagged(X[c].values, L)])
    coef = np.linalg.lstsq(A[:o][tr], y[:o][tr], rcond=None)[0]
    res = y[:o] - A[:o] @ coef
    last = res[tr][-3:].mean()
    r2 = 1 - res[tr].var() / max(y[:o][tr].var(), 1e-12)
    return A[tf] @ coef + last * 0.75 ** (tf - o + 1), coef, float(r2)


def g_forecast(y, ok, X, T0, use_macro=True):
    """Forecast of the (log) family demand index for T0 .. T_ALL-1.

    Each candidate driver (indicator, lag 0-6) is scored out-of-sample: fitted on the 48 months before an inner
    origin and asked to predict the following 19 months (the same task as the real forecast), with the published
    indicator path as input. The best lag of every indicator is kept; indicators within 15% of the best score
    are averaged (weights 1/score^2). 'No driver' (level persistence) competes on equal terms."""
    end = C.T_ALL
    base_pred, _, _ = _g_fit_predict(y, ok, X, T0, None, end)
    info = dict(terms=[], method="persistence", cv_rmse=None, cv_rmse_persistence=None)
    if not use_macro:
        return base_pred, info
    inner = [o for o in (T0 - 19, T0 - 25, T0 - 31, T0 - 37) if o >= 42]
    cands = [None] + [(c, L) for c in MACRO_CAND for L in range(MAX_LAG + 1)]
    if inner:
        score = {}
        for cand in cands:
            errs = []
            for o in inner:
                hi = min(o + 19, T0)
                pr, _, _ = _g_fit_predict(y, ok, X, o, cand, hi)
                m = ok[o:hi]
                if m.sum() >= 6:
                    errs.append(np.sqrt(np.mean((pr[m] - y[o:hi][m]) ** 2)))
            score[cand] = float(np.mean(errs)) if errs else np.inf
        info["method"] = f"rolling-origin validation ({len(inner)} inner origins, 19-month horizon)"
    else:                                   # too little history for inner origins: in-sample fit, strict threshold
        score = {None: 1.0}
        for cand in cands[1:]:
            _, _, r2 = _g_fit_predict(y, ok, X, T0, cand, end)
            score[cand] = float(np.sqrt(max(1 - r2, 1e-6))) if r2 >= 0.45 else np.inf
        info["method"] = "in-sample fit (history too short for inner origins)"
    # combine the out-of-sample score with how well the candidate explains the last four years
    comb = {}
    for cand, sc in score.items():
        if not np.isfinite(sc):
            continue
        r2 = 0.0
        if cand is not None:
            _, coef, r2 = _g_fit_predict(y, ok, X, T0, cand, end)
            if coef is None or np.sign(coef[1]) != MACRO_SIGN[cand[0]]:
                continue                                   # wrong economic sign: treated as spurious
            r2 = max(r2, 0.0)
        comb[cand] = sc * np.sqrt(max(1.0 - r2, 0.02))
    best_per_ind = {}
    for cand, sc in comb.items():
        key = None if cand is None else cand[0]
        if key not in best_per_ind or sc < best_per_ind[key][1]:
            best_per_ind[key] = (cand, sc)
    best = min(v[1] for v in best_per_ind.values())
    keep = sorted([(cand, sc) for cand, sc in best_per_ind.values() if sc <= 1.6 * best], key=lambda v: v[1])[:3]
    wsum = sum(1 / max(sc, 1e-6) ** 2 for _, sc in keep)
    pred = np.zeros(end - T0)
    for cand, sc in keep:
        w = (1 / max(sc, 1e-6) ** 2) / wsum
        pr, coef, r2 = _g_fit_predict(y, ok, X, T0, cand, end)
        pred += w * pr
        if cand is not None:
            info["terms"].append(dict(indicator=cand[0], lag=int(cand[1]), beta=float(coef[1]), weight=float(w),
                                      r2=r2, cv_rmse=float(score[cand])))
        else:
            info["persistence_weight"] = float(w)
    best = min(score.values())
    info["cv_rmse"] = float(best)
    info["cv_rmse_persistence"] = float(score[None])
    info["lag_scores"] = {c: [None if not np.isfinite(score[(c, L)]) else round(score[(c, L)], 4)
                              for L in range(MAX_LAG + 1)] for c in MACRO_CAND}
    return pred, info


def _successor_slope(k, sku_eff, exists) -> float:
    """How much of a predecessor's above/below-average standing carries over to its successor."""
    pairs = k.loc[exists & k["replaces"].notna(), ["SKU_ID", "replaces"]].drop_duplicates()
    x = np.array([sku_eff.get(p, np.nan) for p in pairs["replaces"]])
    y = np.array([sku_eff.get(s, np.nan) for s in pairs["SKU_ID"]])
    g = np.isfinite(x) & np.isfinite(y)
    if g.sum() >= 4 and (x[g] ** 2).sum() > 0:
        return float(np.clip((x[g] * y[g]).sum() / (x[g] ** 2).sum(), 0.0, 1.0))
    return 0.5


# ----------------------------------------------------------------------------- prediction
def forecast(pn: Panel, fit: Fit, horizon: int = C.H_FC) -> np.ndarray:
    """Point forecast (expected unconstrained demand) for T0 .. T0+horizon-1; NaN where the series has no row."""
    T0 = fit.T0
    cols = np.arange(T0, min(T0 + horizon, C.T_ALL))
    F = fit.level[:, None] * fit.shape[:, cols]
    first = pn.keys["first"].values
    eol = pn.keys["eol_t"].values
    F = np.where(cols[None, :] < first[:, None], np.nan, F)
    F = np.where(cols[None, :] > eol[:, None], 0.0, F)
    return F


def fitted_history(fit: Fit) -> np.ndarray:
    """In-sample expected orders with the current level and pattern (used for diagnostics / imputation)."""
    return fit.level[:, None] * fit.shape[:, :C.T_HIST]
