"""
sim_fed_30d.py — How often would a FAIR (efficient) market score as low as the real
Fed market on the 30-day movement test?  Uses the real Fed sample from main_30d.py
(output/main30_contracts.csv): the same contracts, starting prices, events and number
of daily steps.

Efficient market by construction, per event:
  latent Z ~ N(0,1); contract k (start price p_k) pays if Z < c_k, c_k = Phi^-1(p_k)
  -> every contract starts at exactly its real price, ladders stay consistent.
  Each day, with probability lam, news arrives: s = Z + e, e ~ N(0, sig^2).
  Price = Bayesian posterior Pr(Z < c_k | news so far)  -> an exact martingale.
  Prices are rounded to 0.5c and kept in [0.5c, 99.5c] like real midpoints.
  Settings vary how jumpy news is (lam) and how much is known by the close (K).
Reported: share of simulated samples with AL <= real AL, and path-free <= real.
"""
import numpy as np, pandas as pd
from scipy.stats import norm
rng = np.random.default_rng(20261209); R = 2000
C = pd.read_csv("output/main30_contracts.csv"); F = C[(C.group == "fed") & C.p0.between(0.03, 0.97)].reset_index(drop=True)
real_AL = F.m.sum() / F.u.sum(); real_PF = F.pf.sum() / F.u.sum()

EV = [(norm.ppf(g.p0.values), g.p0.values, g.days.values.astype(int)) for _, g in F.groupby("event")]
U = F.u.sum()

def one(lam, K, rng):
    num = 0.0; pf = 0.0
    for c, p0, days in EV:
        n = max(int(days.max()), 1); sig2 = lam * n / K
        z = rng.standard_normal()
        news = rng.random(n) < lam
        s = z + rng.standard_normal(n) * np.sqrt(sig2)
        prec = 1 + np.cumsum(news) / sig2; mu = np.cumsum(news * s) / sig2 / prec
        P = norm.cdf((c[:, None] - mu[None, :]) * np.sqrt(prec)[None, :])
        P = np.clip(np.round(P * 200) / 200, 0.005, 0.995)
        y = (z < c).astype(float)
        for j in range(len(c)):
            path = np.concatenate([[p0[j]], P[j, n - days[j]:]])
            num += np.sum(np.diff(path) ** 2) + (y[j] - path[-1]) ** 2
        pf += np.sum((y - p0) ** 2)
    return num / U, pf / U

L = [f"Real Fed sample: {F.event.nunique()} events, {len(F)} contracts; AL = {real_AL:.3f}, path-free = {real_PF:.3f}",
     f"{R} simulated efficient markets per setting\n",
     f"{'news arrives':>14} {'info by close':>14} {'mean AL':>8} {'P(AL<=real)':>12} {'P(path-free<=real)':>19}"]
for lam in [0.1, 0.3, 1.0]:
    for K in [1, 4, 16]:
        sims = np.array([one(lam, K, rng) for _ in range(R)])
        L.append(f"{('%d%% of days' % (lam*100)):>14} {K:>14} {sims[:,0].mean():8.3f} "
                 f"{(sims[:,0] <= real_AL).mean():12.3f} {(sims[:,1] <= real_PF).mean():19.3f}")
txt = "\n".join(L); print(txt); open("output/sim_fed_30d_output.txt", "w").write(txt + "\n")

# Robustness: meetings in the same calendar year share part of their news (correlation rho),
# which shrinks the effective number of independent events.
YEARS = [g.year.iloc[0] for _, g in F.groupby("event")]
def one_corr(lam, K, rho, rng):
    W = {y: rng.standard_normal() for y in set(YEARS)}
    num = 0.0; pf = 0.0
    for (c, p0, days), yr in zip(EV, YEARS):
        n = max(int(days.max()), 1); sig2 = lam * n / K
        z = np.sqrt(rho) * W[yr] + np.sqrt(1 - rho) * rng.standard_normal()
        news = rng.random(n) < lam
        s = z + rng.standard_normal(n) * np.sqrt(sig2)
        prec = 1 + np.cumsum(news) / sig2; mu = np.cumsum(news * s) / sig2 / prec
        P = np.clip(np.round(norm.cdf((c[:, None] - mu[None, :]) * np.sqrt(prec)[None, :]) * 200) / 200, 0.005, 0.995)
        y = (z < c).astype(float)
        for j in range(len(c)):
            path = np.concatenate([[p0[j]], P[j, n - days[j]:]])
            num += np.sum(np.diff(path) ** 2) + (y[j] - path[-1]) ** 2
        pf += np.sum((y - p0) ** 2)
    return num / U, pf / U
L2 = ["\nLinked meetings (same-year correlation rho), news on 30% of days, info by close = 4"]
for rho in [0.25, 0.5, 0.75]:
    sims = np.array([one_corr(0.3, 4, rho, rng) for _ in range(R)])
    L2.append(f"  rho={rho}: mean AL {sims[:,0].mean():.3f}, sd {sims[:,0].std():.3f}, "
              f"P(AL<=real) {(sims[:,0] <= real_AL).mean():.3f}, P(path-free<=real) {(sims[:,1] <= real_PF).mean():.3f}")
t2 = "\n".join(L2); print(t2); open("output/sim_fed_30d_output.txt", "a").write(t2 + "\n")
