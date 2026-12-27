"""
calibration_wcb.py  —  Phase 2c: favourite–longshot calibration with a wild
cluster (score) bootstrap, suitable for few clusters (~30–45 events).

Model:  logit P(Y=1) = alpha + beta * logit(price)      (price = midpoint)
        H0: beta = 1 (no FLB).  beta > 1 = favourite–longshot bias.

Why: ordinary cluster-robust standard errors over-reject with few clusters,
and the event bootstrap CIs were too narrow (independent review). The wild
cluster score bootstrap (Kline & Santos 2012) imposes H0, needs only the
restricted fit (no refitting per draw, so it is stable when the data nearly
separate), and uses Webb 6-point weights, recommended for small numbers of
clusters. Confidence intervals are found by test inversion over a grid.

Also: a Fed-vs-unemployment comparison test (H0: same slope), at horizons
where Fed has enough mid-priced contracts.

Usage: python calibration_wcb.py [data_dir] [--selftest]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
B = 1999
WEBB = np.array([-np.sqrt(1.5), -1, -np.sqrt(.5), np.sqrt(.5), 1, np.sqrt(1.5)])
rng = np.random.default_rng(20261110)


def logit(p):
    return np.log(p / (1 - p))


def fit_offset(X, y, offset, iters=100):
    """Logistic regression of y on X with a fixed offset (Newton)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(X @ b + offset, -30, 30)))
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None]) + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = 1 / (1 + np.exp(-np.clip(X @ b + offset, -30, 30)))
    return b, mu


def score_test(Xr, z, y, offset, groups, weights_draws):
    """Wild cluster score bootstrap for H0: coefficient on z equals the value
    already built into `offset`. Xr = the other regressors (restricted model).
    Returns (signed stat, two-sided p, one-sided p for positive score)."""
    _, mu = fit_offset(Xr, y, offset)
    w = mu * (1 - mu)
    # efficient score for z: partial out Xr using the Fisher weights
    coef = np.linalg.solve(Xr.T @ (Xr * w[:, None]), Xr.T @ (z * w))
    zt = z - Xr @ coef
    contrib = zt * (y - mu)
    ug, inv = np.unique(groups, return_inverse=True)
    S = np.bincount(inv, weights=contrib, minlength=len(ug))
    t = S.sum() / np.sqrt((S ** 2).sum())
    V = weights_draws[:, :len(ug)]                         # B x G
    num = (V * S).sum(1)
    den = np.sqrt(((V * S) ** 2).sum(1))
    tb = num / den
    return t, np.mean(np.abs(tb) >= abs(t)), np.mean(tb >= t)


def calibrate(df, grid=np.round(np.arange(0.3, 4.01, 0.01), 2)):
    """beta-hat, WCB p-values for beta = 1, and a 95% CI by test inversion."""
    x = logit(df["price"].values)
    y = df["y"].values.astype(float)
    g = df["event_ticker"].values
    G = len(np.unique(g))
    Wd = rng.choice(WEBB, size=(B, G))
    X = np.column_stack([np.ones_like(x), x])
    b, _ = fit_offset(X, y, np.zeros_like(x))
    Xr = np.ones((len(x), 1))
    t, p2, p1 = score_test(Xr, x, y, 1.0 * x, g, Wd)
    keep = [b0 for b0 in grid if score_test(Xr, x, y, b0 * x, g, Wd)[1] > 0.05]
    lo, hi = (min(keep), max(keep)) if keep else (np.nan, np.nan)
    edge = keep and (lo == grid[0] or hi == grid[-1])
    return dict(n=len(df), events=G, beta_hat=b[1], ci_lo=lo, ci_hi=hi,
                ci_hits_grid_edge=bool(edge), p_beta1=p2, p_FLB_one_sided=p1)


def compare(df):
    """H0: Fed and unemployment share one slope (group-specific intercepts)."""
    x = logit(df["price"].values)
    y = df["y"].values.astype(float)
    u = (df["group"] == "unemp").values.astype(float)
    g = df["event_ticker"].values
    G = len(np.unique(g))
    Wd = rng.choice(WEBB, size=(B, G))
    Xr = np.column_stack([np.ones_like(x), u, x])          # common slope
    X = np.column_stack([Xr, x * u])
    b, _ = fit_offset(X, y, np.zeros_like(x))
    t, p2, _ = score_test(Xr, x * u, y, np.zeros_like(x), g, Wd)
    return dict(n=len(df), events=G, slope_fed=b[2], slope_unemp=b[2] + b[3],
                difference=b[3], p_same_slope=p2)


def selftest(reps=300):
    """Size and power check on simulated Kalshi-like ladders."""
    import power_simulation as S
    S.rng = np.random.default_rng(5)
    global B
    B = 499
    print("Self-test: how often does the WCB test reject beta = 1 at 5%?")
    for kind, G in [("fed", 31), ("unemp", 45)]:
        for b in [1.0, 1.5]:
            rej = 0
            for _ in range(reps):
                y, p, ev = S.simulate_events(G, b, kind, 0.12, n_strikes=11)
                k = (p >= 0.03) & (p <= 0.97)
                d = pd.DataFrame(dict(y=y[k], price=p[k], event_ticker=ev[k]))
                if d.event_ticker.nunique() < 5 or d.y.nunique() < 2:
                    continue
                Wd = rng.choice(WEBB, size=(B, d.event_ticker.nunique()))
                x = logit(d.price.values)
                rej += score_test(np.ones((len(d), 1)), x, d.y.values.astype(float), x,
                                  d.event_ticker.values, Wd)[1] < 0.05
            lab = "false-positive rate (want ~5%)" if b == 1 else "power"
            print(f"  {kind:5s} {G} events, true b={b}: {lab} = {rej / reps:.1%}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    p = pd.read_csv(OUT / "snapshot_panels.csv")          # from build_panels.py
    p = p.dropna(subset=["price"])
    main = p[p.price.between(0.03, 0.97)]
    rows, comp = [], []
    for h in ["T-1d", "T-7d", "T-14d", "T-30d", "T-45d"]:
        for grp in ["fed", "unemp"]:
            d = main[(main.horizon == h) & (main.group == grp)]
            if d.event_ticker.nunique() >= 8 and d.y.nunique() == 2:
                rows.append(dict(horizon=h, group=grp, **calibrate(d)))
        d = main[main.horizon == h]
        if (d.group == "fed").sum() >= 25 and d[d.group == "fed"].y.nunique() == 2:
            comp.append(dict(horizon=h, **compare(d)))
    R = pd.DataFrame(rows).round(3)
    C = pd.DataFrame(comp).round(3)
    R.to_csv(OUT / "calibration_wcb.csv", index=False)
    C.to_csv(OUT / "calibration_compare.csv", index=False)
    pd.set_option("display.width", 220)
    print("Calibration slope (beta > 1 = favourite–longshot bias), contracts priced 3c–97c,")
    print("wild cluster score bootstrap (Webb weights), 95% CI by test inversion:\n")
    print(R.to_string(index=False))
    print("\nFed vs unemployment: same slope?\n")
    print(C.to_string(index=False) if len(C) else "  (no horizon with enough Fed contracts)")
