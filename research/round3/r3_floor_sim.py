"""Round 3: theoretical WAPE floor under an AR(1)-deviation + iid lognormal noise model (Kalman-optimal median forecast)."""
from pathlib import Path

import numpy as np

rng = np.random.default_rng(1)
S, T = 4000, 140
OUT_DIR = Path(__file__).resolve().parents[2] / "scratch" / "r3_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)
out = open(OUT_DIR / "floor_sim.txt", "w", encoding="utf-8")


def sim(phi, tau, sigma, name):
    # stationary AR(1) deviation d (sd tau) plus iid noise eps (sd sigma) in logs; y = exp(d + eps - 0.5*(var))
    innov = tau * np.sqrt(1 - phi ** 2)
    d = np.zeros((S, T))
    d[:, 0] = rng.normal(0, tau, S)
    for t in range(1, T):
        d[:, t] = phi * d[:, t - 1] + rng.normal(0, innov, S)
    eps = rng.normal(0, sigma, (S, T))
    ly = d + eps
    # Kalman filter for the state d (known parameters), origin at T0 = 100
    T0 = 100
    m = np.zeros(S)
    P = np.full(S, tau ** 2)
    for t in range(T0 + 1):
        # predict
        if t > 0:
            m = phi * m
            P = phi ** 2 * P + innov ** 2
        # update with observation ly[t] = d + eps
        K = P / (P + sigma ** 2)
        m = m + K * (ly[:, t] - m)
        P = (1 - K) * P
    res = []
    tot_abs, tot_act = 0.0, 0.0
    per_h = []
    for h in range(1, 20):
        mu = phi ** h * m
        var_h = phi ** (2 * h) * P + tau ** 2 * (1 - phi ** (2 * h))
        pred = np.exp(mu)                                   # conditional median of exp(d + eps) given the data (eps has median 1)
        act = np.exp(ly[:, T0 + h])
        per_h.append((np.abs(act - pred).sum() / act.sum()))
        tot_abs += np.abs(act - pred).sum()
        tot_act += act.sum()
    wape = tot_abs / tot_act
    out.write(f"{name:48s} phi={phi:.2f} tau={tau:.3f} sigma={sigma:.2f}: WAPE avg h1-19 {wape:.4f}; h=1 {per_h[0]:.4f}, h=10 {per_h[9]:.4f}, h=19 {per_h[18]:.4f}\n")
    return wape


sim(0.93, 0.14, 0.30, "AR1 deviation (matches observed ACF) + noise")
sim(0.93, 0.14, 0.32, "same, sigma 0.32")
sim(0.0, 0.0001, 0.30, "pure iid noise, no level deviation")
sim(0.95, 0.12, 0.30, "AR1 slower/smaller")
sim(0.90, 0.16, 0.30, "AR1 faster/larger")
# naive forecast with known stationary mean only (ignores the filter): upper bound on what a flat level gives
out.close()
