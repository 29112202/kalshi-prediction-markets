"""
anchoring.py  —  Does Kalshi's Fed market track the fed funds futures market?

For each FOMC meeting, both markets make a last forecast just before the
2pm ET decision (Kalshi closes 1:55pm ET; the futures window starts 1:50pm).
  Kalshi miss   = 0.25 * sum_k (Y_k - P_k)  over the meeting's strike ladder,
                  P_k = last price at or before close  (pp; actual - expected,
                  within the range the ladder covers)
  Futures miss  = MP1 from the SF Fed USMPD (Acosta et al. 2025): futures-implied
                  surprise in the target rate at the statement, 30-min window (pp)
If Kalshi is anchored to futures, the misses agree: slope ~1, intercept ~0.
Also reports how often futures were surprised at all (the "few surprises" check).
Usage: python anchoring.py data data/USMPD.xlsx
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_panels as BP
from news_reaction import ladder_prices
OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261209); B = 5000

def build(m, c, usmpd):
    m = m[m.group == "fed"]
    c = c[c.group == "fed"][["ticker", "event_ticker", "datetime", "price"]]
    u = pd.read_excel(usmpd, "Statements")
    u = u[u.Unscheduled == 0].assign(date=lambda d: pd.to_datetime(d.Date).dt.date)
    rows = []
    for ev, close in m.groupby("event_ticker").close_time.first().sort_values().items():
        fm = m[m.event_ticker == ev].sort_values("k")
        k = fm.set_index("ticker")["k"]
        p = ladder_prices(c[c.event_ticker == ev], k, close)
        if p is None:
            continue
        y = fm["y"].values
        pmf = np.append(1 - p[0], np.append(-np.diff(p), p[-1]))
        date = close.tz_convert("America/New_York").date()
        hit = u[u.date == date]
        rows.append(dict(event=ev, date=date, n_strikes=len(k),
                         kalshi_E=k.values.min() + 0.25 * p.sum(),
                         kalshi_miss=0.25 * float(np.sum(y - p)),
                         kalshi_max_prob=float(pmf.max()),
                         futures_miss=float(hit.MP1.iloc[0]) if len(hit) else np.nan))
    return pd.DataFrame(rows)

def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    b, a = np.polyfit(x, y, 1); n = len(x); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.var(x[i]) > 0: bs.append(np.polyfit(x[i], y[i], 1))
    bs = np.array(bs)
    return dict(n=n, slope=b, slope_ci=np.quantile(bs[:, 0], [.025, .975]).round(2).tolist(),
                intercept=a, int_ci=np.quantile(bs[:, 1], [.025, .975]).round(3).tolist(),
                corr=np.corrcoef(x, y)[0, 1])

if __name__ == "__main__":
    BP.DATA = Path(sys.argv[1]); m, c = BP.load()
    D = build(m, c, sys.argv[2]); D.to_csv(OUT / "anchoring_events.csv", index=False)
    pd.set_option("display.width", 200)
    L = []; P = lambda *s: L.append(" ".join(str(x) for x in s))
    P("KALSHI vs FED FUNDS FUTURES at each FOMC decision (misses in percentage points)\n")
    P(D.round(4).to_string(index=False))
    M = D.dropna(subset=["futures_miss"])
    P(f"\nMatched meetings: {len(M)} of {len(D)}")
    for name, S in [("All matched", M), ("Ladders with >=3 strikes", M[M.n_strikes >= 3])]:
        r = fit(S.futures_miss, S.kalshi_miss)
        P(f"\n{name}: n={r['n']}  corr={r['corr']:.2f}  slope={r['slope']:.2f} {r['slope_ci']}"
          f"  intercept={r['intercept']:.4f} {r['int_ci']}")
        P(f"  mean |miss|: Kalshi {S.kalshi_miss.abs().mean():.4f}  futures {S.futures_miss.abs().mean():.4f}"
          f"   mean miss: Kalshi {S.kalshi_miss.mean():+.4f}  futures {S.futures_miss.mean():+.4f}")
        big = S[S.futures_miss.abs() >= 0.01]
        same = (np.sign(big.kalshi_miss) == np.sign(big.futures_miss)).mean() if len(big) else np.nan
        P(f"  meetings where futures miss >= 1bp: {len(big)}; Kalshi miss same direction in {same:.0%}")
    P("\nHOW OFTEN WERE FUTURES SURPRISED AT ALL (all scheduled meetings Jul 2021 - Oct 2026)")
    u = pd.read_excel(sys.argv[2], "Statements"); u = u[(u.Date >= "2021-07-01") & (u.Unscheduled == 0)]
    a = u.MP1.abs()
    for t in [0.01, 0.025, 0.05, 0.10]:
        P(f"  |surprise| >= {t:.3f} pp: {(a >= t).sum()} of {len(a)}")
    P(f"  largest: {u.loc[a.idxmax(), 'Date'].date()} {u.MP1[a.idxmax()]:+.3f} pp;  2021-22 largest |MP1| {a[u.Date < '2023'].max():.3f}")
    txt = "\n".join(L); print(txt); (OUT / "anchoring_output.txt").write_text(txt)

def robustness(D):
    M = D.dropna(subset=["futures_miss"])
    out = []
    for name, S in [("Without Sep 2024", M[M.event != "FED-24SEP"]),
                    ("Without Sep 2024 and Jul 2026", M[~M.event.isin(["FED-24SEP", "KXFED-26JUL"])]),
                    ("2022-2023 only", M[M.event.str.contains("-22|-23")])]:
        r = fit(S.futures_miss, S.kalshi_miss)
        out.append(f"{name}: n={r['n']}  corr={r['corr']:.2f}  slope={r['slope']:.2f} {r['slope_ci']}  intercept={r['intercept']:.4f}")
    return "\n".join(out)

if __name__ == "__main__":
    rng = np.random.default_rng(20261209)   # fresh seed so this block reproduces on its own
    t = robustness(D)
    print("\nROBUSTNESS\n" + t)
    with open(OUT / "anchoring_output.txt", "a") as f: f.write("\n\nROBUSTNESS\n" + t + "\n")
