"""
fed_explain.py — Where does the Fed under-movement come from?
The movement score AL = sum(m) / sum(u): m = total squared movement incl. the final jump
to the outcome, u = P0(1-P0) = starting uncertainty. A fair market has E[m] = E[u] in
every price band. This splits sum(u) - sum(m) (the "missing movement") by start-price
band, recomputes AL without the near-certain band, and checks what it would have cost
to correct the top band (buy at the ask, pay the fee, hold to the result).
Usage: python fed_explain.py   (reads output/main30_contracts.csv and data/)
"""
import sys; from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent)); import build_panels as BP
rng = np.random.default_rng(20261218); B = 4000
C = pd.read_csv("output/main30_contracts.csv")
C = C[C.p0.between(0.03, 0.97)].copy()
bands = [0, .10, .25, .50, .75, .90, 1.0]; labels = ["<10c", "10-25c", "25-50c", "50-75c", "75-90c", ">90c"]
C["band"] = pd.cut(C.p0, bands, labels=labels, include_lowest=True)
C["fav"] = np.where(C.p0 >= 0.5, C.p0, 1 - C.p0)          # price of the more likely side
C["fav_won"] = np.where(C.p0 >= 0.5, C.y, 1 - C.y)
C["fav_band"] = pd.cut(C.fav, [.5, .75, .90, 1.0], labels=["50-75c", "75-90c", ">90c"], include_lowest=True)
L = []; P = lambda *a: L.append(" ".join(str(x) for x in a))

def boot_al(S, keep=None):
    ev = S.event.unique(); g = {e: d for e, d in S.groupby("event")}; out = []
    for _ in range(B):
        d = pd.concat([g[e] for e in rng.choice(ev, len(ev))])
        if keep is not None: d = d[keep(d)]
        if d.u.sum() > 0: out.append(d.m.sum() / d.u.sum())
    return np.quantile(out, [.025, .975]).round(2).tolist()

for grp, name in [("fed", "FED"), ("unemp", "UNEMPLOYMENT")]:
    S = C[C.group == grp]; tot_gap = S.u.sum() - S.m.sum()
    P(f"\n===== {name}: {S.event.nunique()} events, {len(S)} contracts; AL = {S.m.sum()/S.u.sum():.3f} {boot_al(S)}")
    P(f"Missing movement sum(u) - sum(m) = {tot_gap:.3f}  (negative = too much movement)\n")
    P("By the price of the more likely side (favourite) at the start:")
    P(f"{'favourite':>10} {'n':>4} {'avg price':>9} {'won':>6} {'uncertainty':>11} {'movement':>9} {'AL':>6} {'share of gap':>12}")
    for b, d in S.groupby("fav_band", observed=True):
        P(f"{b:>10} {len(d):>4} {d.fav.mean():>9.3f} {d.fav_won.mean():>6.3f} {d.u.sum():>11.3f} {d.m.sum():>9.3f} "
          f"{d.m.sum()/d.u.sum():>6.2f} {(d.u.sum()-d.m.sum())/tot_gap:>12.0%}")
    top = S[S.fav > 0.90]; rest = S[S.fav <= 0.90]
    P(f"\nAL without favourites above 90c: {rest.m.sum()/rest.u.sum():.3f} {boot_al(S, lambda d: d.fav <= 0.90)}  ({len(rest)} contracts)")
    P(f"Favourites above 90c: {len(top)} contracts, won {int(top.fav_won.sum())}; "
      f"expected wins at their prices {top.fav.sum():.1f}")
    # how much of the top band's movement is the final jump vs the 30-day path
    P(f"  path movement (excl. final jump) {top.ss.sum():.4f} of total {top.m.sum():.4f}")

# ---- limits to arbitrage: cost of buying Fed favourites above 90c at the ask
BP.DATA = Path("data"); m, c = BP.load()
closes = m.set_index("ticker").close_time
F = C[(C.group == "fed") & (C.fav > 0.90)]
rows = []
for _, r in F.iterrows():
    start = closes[r.ticker] - pd.Timedelta(days=int(r.days))
    q = c[(c.ticker == r.ticker) & (c.datetime <= start)].tail(1)
    if q.empty or not q.two_sided.iloc[0]: continue
    a, b = q.ask_close.iloc[0], q.bid_close.iloc[0]
    cost = a if r.p0 >= 0.5 else 1 - b               # buy YES at ask, or NO at 1 - bid
    fee = 0.07 * cost * (1 - cost)
    rows.append(dict(ticker=r.ticker, mid=r.fav, cost=cost, fee=fee, won=r.fav_won, profit=r.fav_won - cost - fee))
A = pd.DataFrame(rows)
P(f"\n===== LIMITS TO ARBITRAGE: buying Fed favourites priced above 90c, 30 days out ({len(A)} with a two-sided quote)")
if len(A):
    P(f"average midpoint {A.mid.mean():.3f}, average cost at the ask {A.cost.mean():.3f}, average fee {A.fee.mean()*100:.2f}c")
    P(f"won {int(A.won.sum())} of {len(A)}; average profit per contract {A.profit.mean()*100:+.2f}c "
      f"(max possible if all win: {(1-A.cost-A.fee).mean()*100:.2f}c)")
    P(f"return on money tied up for ~30 days: {(A.profit.sum()/ (A.cost+A.fee).sum())*100:+.2f}%")
txt = "\n".join(L); print(txt); Path("output/fed_explain_output.txt").write_text(txt + "\n")

# ---- second look: favourites priced 50-90c — did prices drift towards the outcome?
from scipy.stats import norm
L2 = ["\n===== FAVOURITES 50-90c: path vs final jump, and favourites' win rate"]
for grp, name in [("fed", "Fed"), ("unemp", "Unemployment")]:
    S = C[(C.group == grp)]
    for lo, hi in [(.5, .75), (.75, .90), (.5, .97)]:
        d = S[(S.fav > lo) & (S.fav <= hi)] if lo > .5 else S[(S.fav >= lo) & (S.fav <= hi)]
        jump = d.m - d.ss
        # exact Poisson-binomial tail: P(wins >= observed) if prices were right
        pmf = np.array([1.0])
        for p in d.fav: pmf = np.convolve(pmf, [1 - p, p])
        k = int(d.fav_won.sum()); pval = pmf[k:].sum()
        L2.append(f"{name:>12} fav {lo*100:.0f}-{hi*100:.0f}c: n={len(d):>3}  expected wins {d.fav.sum():6.1f}  actual {k:>3}  "
                  f"P(>= actual | fair) = {pval:.3f}   path share of movement {d.ss.sum()/d.m.sum():.0%}  AL {d.m.sum()/d.u.sum():.2f}")
t2 = "\n".join(L2); print(t2); open("output/fed_explain_output.txt", "a").write(t2 + "\n")

# ---- third look: predictable drift. In a fair market the favourite's price has no expected
# change between the start and the last price before the result: E[f_end - f_start] = 0.
rng = np.random.default_rng(20261218)   # fresh seed for this block, so it reproduces on its own
L3 = ["\n===== DRIFT: average change in the favourite's price from 30 days out to the last price before the result"]
C["jump"] = (C.m - C.ss).clip(lower=0)
C["fav_end"] = np.where(C.fav_won == 1, 1 - np.sqrt(C.jump), np.sqrt(C.jump))
C["drift"] = C.fav_end - C.fav
for grp, name in [("fed", "Fed"), ("unemp", "Unemployment")]:
    S = C[C.group == grp]; ev = S.event.unique(); g = {e: d for e, d in S.groupby("event")}
    bs = [pd.concat([g[e] for e in rng.choice(ev, len(ev))]).drift.mean() for _ in range(B)]
    lo, hi = np.quantile(bs, [.025, .975])
    L3.append(f"{name:>12}: mean drift {S.drift.mean()*100:+.1f}c [{lo*100:+.1f}, {hi*100:+.1f}]   "
              f"favourite's price at the end {S.fav_end.mean():.3f} vs start {S.fav.mean():.3f}; "
              f"share of contracts drifting towards the favourite {(S.drift > 0).mean():.0%}")
t3 = "\n".join(L3); print(t3); open("output/fed_explain_output.txt", "a").write(t3 + "\n")
