"""
power_simulation.py  —  Can ~24 Fed and ~36 unemployment events detect a
favourite-longshot bias?  Run BEFORE collecting the full dataset.

Idea in one paragraph
---------------------
We invent fake Kalshi data where we KNOW the truth, then run the exact test
planned for the real data and count how often it gets the right answer.
Each fake event has a ladder of strikes ("above 4.1%", "above 4.2%", ...)
settled by ONE realised number, so strikes within an event are correlated,
just like the real market. Prices are distorted by a known calibration
slope b (b = 1: no bias; b > 1: longshots overpriced), plus trader noise,
then rounded to whole cents and floored at 1c / capped at 99c like Kalshi.

Model fitted (same as the main analysis):
    logit P(Y = 1) = alpha + beta * logit(price),  H0: beta = 1
Standard errors: (a) naive, treating every strike as independent;
(b) clustered by event (CR1) with t(G-1) critical values.

Only numpy/scipy are needed.  python power_simulation.py
"""

import numpy as np
from scipy import stats

rng = np.random.default_rng(20261109)


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def simulate_events(G, b, kind, sigma, tau=0.25, round_cents=True):
    """Return (y, price, event_id) for G events of one market type.

    kind  'unemp': outcome reported to 0.1pp, strikes every 0.1pp, 8 strikes
          'fed'  : rate moves in 0.25 steps, strikes every 0.25, 6 strikes
    sigma         uncertainty about the outcome at the snapshot horizon
                  (in units of the outcome: pp for unemployment, % for Fed)
    b             true calibration slope (1 = calibrated, >1 = FLB)
    tau           sd of trader noise in log-odds (disagreement / stale quotes)
    """
    step, n_strikes = (0.1, 8) if kind == "unemp" else (0.25, 6)
    ys, ps, gs = [], [], []
    for g in range(G):
        m = rng.uniform(-0.5, 0.5) * step               # forecast centre
        x = rng.normal(m, sigma)                        # realised outcome
        x_rep = np.round(x / step) * step               # reported value
        # strike ladder centred on the forecast
        k = (np.arange(n_strikes) - (n_strikes - 1) / 2) * step + np.round(m / step) * step
        k = k - step / 2 if n_strikes % 2 == 0 else k
        # true probability that the REPORTED value exceeds each strike
        pi = 1 - stats.norm.cdf((k + step / 2 - m) / sigma)
        pi = np.clip(pi, 1e-6, 1 - 1e-6)
        y = (x_rep > k + 1e-9).astype(float)
        # market price: compressed (b>1) log-odds + noise, then Kalshi ticks
        lp = np.log(pi / (1 - pi)) / b + rng.normal(0, tau, n_strikes)
        p = 1 / (1 + np.exp(-lp))
        if round_cents:
            p = np.clip(np.round(p * 100) / 100, 0.01, 0.99)
        ys.append(y); ps.append(p); gs.append(np.full(n_strikes, g))
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)


# ---------------------------------------------------------------------------
# Logistic regression with naive and cluster-robust standard errors
# ---------------------------------------------------------------------------
def logit_fit(X, y, iters=50):
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ beta, -30, 30)
        mu = 1 / (1 + np.exp(-eta))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-9:
            break
    eta = np.clip(X @ beta, -30, 30)
    mu = 1 / (1 + np.exp(-eta))
    H = X.T @ (X * (mu * (1 - mu))[:, None])
    return beta, mu, H


def cluster_vcov(X, y, mu, H, groups):
    Hinv = np.linalg.inv(H)
    scores = X * (y - mu)[:, None]
    ug = np.unique(groups)
    G, n, k = len(ug), len(y), X.shape[1]
    S = np.zeros((G, k))
    for i, g in enumerate(ug):
        S[i] = scores[groups == g].sum(0)
    meat = S.T @ S
    c = G / (G - 1) * (n - 1) / (n - k)                     # CR1 correction
    return c * Hinv @ meat @ Hinv, G


def test_slope(y, p, groups, null=1.0, alpha=0.05):
    lp = np.log(p / (1 - p))
    X = np.column_stack([np.ones_like(lp), lp])
    beta, mu, H = logit_fit(X, y)
    V_naive = np.linalg.inv(H)
    V_cl, G = cluster_vcov(X, y, mu, H, groups)
    z_naive = (beta[1] - null) / np.sqrt(V_naive[1, 1])
    t_cl = (beta[1] - null) / np.sqrt(V_cl[1, 1])
    rej_naive = abs(z_naive) > stats.norm.ppf(1 - alpha / 2)
    rej_cl = abs(t_cl) > stats.t.ppf(1 - alpha / 2, G - 1)
    return beta[1], rej_naive, rej_cl


def test_difference(y, p, groups, is_unemp, alpha=0.05):
    """Pooled model with interaction: does the slope differ by market type?"""
    lp = np.log(p / (1 - p))
    X = np.column_stack([np.ones_like(lp), lp, is_unemp, lp * is_unemp])
    beta, mu, H = logit_fit(X, y)
    V_cl, G = cluster_vcov(X, y, mu, H, groups)
    t = beta[3] / np.sqrt(V_cl[3, 3])
    return abs(t) > stats.t.ppf(1 - alpha / 2, G - 2)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
REPS = 1000
SIGMA = {"unemp": 0.12, "fed": 0.12}   # ~one week before the release


def power_table():
    print("\nA. Power to reject 'no bias' (beta = 1), 5% level, "
          f"{REPS} simulations each")
    print("   b = true slope. b = 1.00 rows show the FALSE-POSITIVE rate "
          "(should be ~5%).\n")
    print(f"   {'market':6s} {'events':>6s} {'b':>5s} {'median b-hat':>14s} "
          f"{'naive SE':>9s} {'clustered':>10s}")
    out = {}
    for kind, G in [("fed", 24), ("unemp", 36), ("unemp", 60)]:
        for b in [1.0, 1.15, 1.3, 1.5]:
            est, rn, rc = [], 0, 0
            for _ in range(REPS):
                y, p, g = simulate_events(G, b, kind, SIGMA[kind])
                bh, a1, a2 = test_slope(y, p, g)
                est.append(bh); rn += a1; rc += a2
            out[(kind, G, b)] = (np.median(est), rn / REPS, rc / REPS)
            print(f"   {kind:6s} {G:6d} {b:5.2f} {np.median(est):14.2f} "
                  f"{rn / REPS:9.0%} {rc / REPS:10.0%}")
        print()
    return out


def floor_check():
    print("B. Does Kalshi's 1c floor / whole-cent pricing create fake bias?")
    print("   (b = 1 throughout: prices are truly calibrated apart from rounding)\n")
    for kind, G in [("unemp", 36), ("fed", 24), ("fed", 200)]:
        for rc in [False, True]:
            est = []
            for _ in range(REPS // 2):
                y, p, g = simulate_events(G, 1.0, kind, SIGMA[kind], round_cents=rc)
                est.append(test_slope(y, p, g)[0])
            lab = "1c floor + cent rounding" if rc else "exact prices"
            print(f"   {kind:5s} {G:3d} events, {lab:25s}: median beta-hat = "
                  f"{np.median(est):.2f}")
    print("   -> any gap between the two rows for a market is FAKE bias "
          "created by Kalshi's price grid.\n")


def difference_power():
    print("C. Power to show Fed and unemployment DIFFER (interaction test, clustered)")
    print("   Fed has b = 1 (no bias); unemployment has the b shown.\n")
    print(f"   {'Fed ev':>6s} {'Unemp ev':>8s} {'unemp b':>8s} {'power':>7s}")
    for Gf, Gu in [(24, 36), (24, 60)]:
        for bu in [1.0, 1.3, 1.5, 2.0]:
            rej = 0
            for _ in range(REPS):
                y1, p1, g1 = simulate_events(Gf, 1.0, "fed", SIGMA["fed"])
                y2, p2, g2 = simulate_events(Gu, bu, "unemp", SIGMA["unemp"])
                y = np.concatenate([y1, y2]); p = np.concatenate([p1, p2])
                g = np.concatenate([g1, g2 + 10_000])
                d = np.concatenate([np.zeros_like(y1), np.ones_like(y2)])
                rej += test_difference(y, p, g, d)
            print(f"   {Gf:6d} {Gu:8d} {bu:8.2f} {rej / REPS:7.0%}")
        print()


if __name__ == "__main__":
    floor_check()
    power_table()
    difference_power()
