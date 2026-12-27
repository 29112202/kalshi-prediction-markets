"""
news_reaction.py  —  Extension: do Kalshi's Fed prices react to jobs-report news?

Idea
----
Each monthly jobs report (8:30am ET) is news for the next Fed decision: higher
unemployment than expected should lower the expected Fed rate. If the Fed
market is efficient, its price should move on the day, in the right direction,
and should NOT keep drifting in the same direction afterwards.

Measures (all from data already downloaded; no outside data)
------------------------------------------------------------
1. Jobs surprise, in percentage points, from Kalshi's own unemployment ladder.
   Contracts k = "rate above K_k", price P_k just before the release, outcome
   Y_k after it, w_k = K_{k+1} - K_k = gap to the next strike (0.1pp in almost
   every ladder; 0.2pp in parts of the Sep-Dec 2022 ladders; last gap = 0.1):
        S = sum_k w_k (Y_k - P_k)
   This is (actual - expected) rate, measured over the range the ladder covers.
2. Fed expected rate (upper bound of the target range) from the ladder of the
   next FOMC meeting, strikes 0.25pp apart:
        E = K_1 + 0.25 * sum_k P_k
   (K_1 = lowest strike; strikes far below the expected rate are priced ~1.)
3. Reaction  = E(release + 6h) - E(just before release)        [same day]
   Drift     = E(release + 7 days) - E(release + 6h)           [afterwards]
   (Drift uses the next FOMC meeting only if it is still more than 7 days away.)

Tests (one observation per jobs report; reports are separate events, so a
plain bootstrap over reports is used, 5,000 draws)
------------------------------------------------------------------------
  Reaction = a + b * S   : efficiency needs b < 0 (rates fall on bad jobs news)
  Drift    = c + d * S   : efficiency needs d = 0 (no slow follow-through)
Also shown separately for reports when the Fed decision was still uncertain
(largest outcome probability below 90%), where a reaction is possible at all.

Usage: python news_reaction.py [data_dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_panels as BP

OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261208)
B = 5000


def ladder_prices(c_ev, strikes, when):
    """Price of each strike at time `when` (last quote at or before it).
    Missing prices are filled to keep the ladder sensible: strikes below the
    lowest priced strike get that strike's price or higher (use 1 if none),
    above the highest get 0, gaps are interpolated. Returns array or None."""
    out = []
    for tk in strikes.index:
        d = c_ev[c_ev.ticker == tk]
        d = d[(d.datetime <= when) & d.price.notna()]
        out.append(d.price.iloc[-1] if len(d) else np.nan)
    p = pd.Series(out, index=strikes.values, dtype=float)
    if p.notna().sum() == 0:
        return None
    p = p.interpolate(limit_area="inside")
    first, last = p.first_valid_index(), p.last_valid_index()
    p[p.index < first] = 1.0
    p[p.index > last] = 0.0
    # enforce "above a higher strike" <= "above a lower strike"
    return np.minimum.accumulate(p.values)


def build(m, c):
    m = m[~m.event_ticker.isin(BP.EXCLUDE)]
    unemp_ev = m[m.group == "unemp"].groupby("event_ticker").close_time.first().sort_values()
    fed_ev = m[m.group == "fed"].groupby("event_ticker").close_time.first().sort_values()
    c = c[["ticker", "event_ticker", "datetime", "price"]]
    rows = []
    for uev, release in unemp_ev.items():
        # --- jobs surprise from the unemployment ladder
        um = m[m.event_ticker == uev].sort_values("k")
        uc = c[c.event_ticker == uev]
        pu = ladder_prices(uc, um.set_index("ticker")["k"], release)
        if pu is None:
            continue
        ks = um["k"].values
        w = np.append(np.diff(ks), 0.1)                 # gap to the next strike (0.1pp; 0.2pp in a few 2022 ladders)
        S = float(np.sum(w * (um["y"].values - pu)))
        # --- next FOMC meeting after the release
        nxt = fed_ev[fed_ev > release + pd.Timedelta(hours=6)]
        if nxt.empty:
            continue
        fev, fclose = nxt.index[0], nxt.iloc[0]
        fm = m[m.event_ticker == fev].sort_values("k")
        fc = c[c.event_ticker == fev]
        k = fm.set_index("ticker")["k"]
        t0, t1, t2 = release, release + pd.Timedelta(hours=6), release + pd.Timedelta(days=7)
        p0, p1 = ladder_prices(fc, k, t0), ladder_prices(fc, k, t1)
        if p0 is None or p1 is None:
            continue
        E = lambda p: k.values.min() + 0.25 * p.sum()
        # how uncertain was the Fed decision before the news? (largest outcome prob)
        pmf = np.append(1 - p0[0], np.append(-np.diff(p0), p0[-1]))
        row = dict(jobs_report=uev, release=release, fed_meeting=fev,
                   days_to_meeting=(fclose - release).total_seconds() / 86400,
                   surprise_pp=S, fed_E_before=E(p0), reaction_pp=E(p1) - E(p0),
                   fed_max_prob=float(pmf.max()))
        if fclose > t2:
            p2 = ladder_prices(fc, k, t2)
            row["drift_pp"] = E(p2) - E(p1) if p2 is not None else np.nan
        else:
            row["drift_pp"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def slope_test(x, y):
    """OLS slope with a bootstrap 95% CI and a two-sided bootstrap p-value
    (resampling reports; p from the share of draws on the other side of 0)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 5 or np.var(x) == 0:
        return dict(n=n, slope=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan)
    b = np.polyfit(x, y, 1)[0]
    bs = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.var(x[i]) > 0:
            bs.append(np.polyfit(x[i], y[i], 1)[0])
    bs = np.array(bs)
    p = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
    return dict(n=n, slope=b, ci_lo=np.quantile(bs, .025), ci_hi=np.quantile(bs, .975), p=p)


if __name__ == "__main__":
    BP.DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    m, c = BP.load()
    D = build(m, c)
    D.to_csv(OUT / "news_reaction_events.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Jobs reports with a usable Fed market: {len(D)}")
    print(D[["jobs_report", "fed_meeting", "days_to_meeting", "surprise_pp", "fed_E_before",
             "reaction_pp", "drift_pp", "fed_max_prob"]].round(3).to_string(index=False))
    rows = []
    for lab, d in [("all reports", D), ("Fed decision uncertain (max prob < 0.9)", D[D.fed_max_prob < 0.9])]:
        for ylab in ["reaction_pp", "drift_pp"]:
            r = slope_test(d.surprise_pp, d[ylab])
            rows.append(dict(sample=lab, outcome=ylab, **r))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "news_reaction_tests.csv", index=False)
    print("\nSlope of Fed expected-rate change on the jobs surprise (pp per pp):")
    print("  reaction: efficiency needs a NEGATIVE slope; drift: efficiency needs ZERO\n")
    print(R.round(3).to_string(index=False))

    # Robustness: drop the two reports with the largest Fed reactions, and the two with the largest surprises
    big_react = D.reaction_pp.abs().nlargest(2).index
    big_surp = D.surprise_pp.abs().nlargest(2).index
    rows = []
    for lab, d in [(f"without 2 largest reactions ({', '.join(D.loc[big_react, 'jobs_report'])})", D.drop(big_react)),
                   (f"without 2 largest surprises ({', '.join(D.loc[big_surp, 'jobs_report'])})", D.drop(big_surp)),
                   ("2021-22 reports only", D[pd.to_datetime(D.release).dt.year <= 2022])]:
        rows.append(dict(sample=lab, outcome="reaction_pp", **slope_test(d.surprise_pp, d.reaction_pp)))
    R2 = pd.DataFrame(rows)
    print("\nRobustness (reaction slope):\n" + R2.round(3).to_string(index=False))
