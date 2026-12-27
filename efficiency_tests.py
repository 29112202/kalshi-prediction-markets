"""
efficiency_tests.py  —  Phase 2b: weak-form (martingale) efficiency tests

Null hypothesis (weak-form efficiency): each contract's price P_t is a
martingale, E[P_t | past prices] = P_{t-1}, ending at the outcome Y in {0,1}.

Price paths
-----------
Kalshi only sends a candle in hours when something changed, so the book state
is carried forward onto a regular hourly grid. Price per hour uses the same
rule as build_panels.py (two-sided midpoint; lone ask <= 3c or lone bid >= 97c
at the extremes; otherwise carry the last informative price). Each path runs
from a fixed start (default 30 days before close) to the close; markets close
just BEFORE the announcement, so the final step is last price -> outcome Y.

Tests (all with event-cluster bootstrap, because strikes in one event share
an outcome)
----------------------------------------------------------------------
1. Augenblick–Lazarus (AL) movement test. For a martingale ending at 0/1,
   E[ sum of squared price changes ] = E[ P_0 (1 - P_0) ]   (initial uncertainty).
   Ratio R = total movement / total initial uncertainty.
   R = 1 efficient;  R > 1 too much movement (over-reaction);  R < 1 too little.
2. Variance ratio VR(q) = var of q-step changes / (q * var of 1-step changes),
   pooled across contracts, pre-close prices only.  VR = 1 under the null;
   VR < 1 mean reversion; VR > 1 momentum / slow adjustment.
3. First-order autocorrelation of price changes (rho_1 = 0 under the null).

Each is computed at hourly and daily sampling. Quote rounding to whole cents
adds measurement noise that inflates movement and pushes VR below 1 at high
frequency; if results change between hourly and daily sampling, noise is the
likely cause, and the daily result is the one to trust.

Usage: python efficiency_tests.py [data_dir] [--selftest]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_panels as BP  # same loading and price rule

EXCLUDE = BP.EXCLUDE
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)
B = 2000  # bootstrap replications
rng = np.random.default_rng(20261110)


# ---------------------------------------------------------------------------
# 1. Regular price paths
# ---------------------------------------------------------------------------
def build_paths(m, c, start_hours):
    """Return dict ticker -> hourly price array (start..close) and outcome."""
    c = c[~c["event_ticker"].isin(EXCLUDE)]
    info = m.set_index("ticker")
    paths = {}
    for tk, d in c.groupby("ticker"):
        close = info.at[tk, "close_time"].floor("h")
        grid = pd.date_range(close - pd.Timedelta(hours=start_hours), close, freq="h")
        g = pd.DataFrame({"datetime": grid})
        # book state at each grid hour (two-sided? spread?) from the LAST candle
        book = pd.merge_asof(g, d[["datetime", "quote_type", "spread"]], on="datetime",
                             direction="backward")
        d = d.dropna(subset=["price"])[["datetime", "price"]]
        if d.empty:
            continue
        s = pd.merge_asof(g, d, on="datetime", direction="backward")["price"].values
        if np.isnan(s[0]):          # no informative price at the start
            continue
        two = (book["quote_type"] == "two-sided").values
        sp = book["spread"].where(two).values
        paths[tk] = dict(p=s, y=int(info.at[tk, "y"]),
                         event=info.at[tk, "event_ticker"], group=info.at[tk, "group"],
                         start_two_sided=bool(two[0]), start_spread=sp[0],
                         median_spread=np.nanmedian(sp) if two.any() else np.nan,
                         share_two_sided=two.mean())
    return paths


# Samples used for the tests. MAIN: the starting price is a genuine two-sided
# midpoint with a spread of at most 10c (otherwise P_0, and so the initial
# uncertainty P_0(1-P_0), is a guess). TIGHT: also a median spread <= 5c over
# the whole window, so quote noise from wide books is small.
SAMPLES = {
    "main (two-sided start, spread<=10c)":
        lambda d: d["start_two_sided"] and d["start_spread"] <= 0.10,
    "tight (also median spread<=5c)":
        lambda d: d["start_two_sided"] and d["start_spread"] <= 0.10 and d["median_spread"] <= 0.05,
    "all contracts":
        lambda d: True,
}


def to_frame(paths, step):
    """Per-contract statistics at a sampling step (hours)."""
    rows = []
    for tk, d in paths.items():
        p = d["p"][::-1][::step][::-1]          # sample backwards from the close
        dp = np.diff(p)
        full = np.append(dp, d["y"] - p[-1])    # include final jump to outcome
        rows.append(dict(ticker=tk, event=d["event"], group=d["group"],
                         p0=p[0], u=p[0] * (1 - p[0]), m=np.sum(full ** 2),
                         m_preclose=np.sum(dp ** 2), final_jump=(d["y"] - p[-1]) ** 2,
                         dp=dp))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Statistics (computed from event-level sums so the bootstrap is cheap)
# ---------------------------------------------------------------------------
QS = (2, 4, 8)


def event_sums(df):
    """Aggregate per event the pieces each statistic needs."""
    rows = []
    for ev, d in df.groupby("event"):
        r = dict(event=ev, group=d["group"].iloc[0], m=d["m"].sum(), u=d["u"].sum(),
                 m_pre=d["m_preclose"].sum(), jump=d["final_jump"].sum())
        num1 = den0 = 0.0
        vr_num = {q: 0.0 for q in QS}
        vr_den = {q: 0.0 for q in QS}
        for dp in d["dp"]:
            if len(dp) < 2:
                continue
            num1 += np.sum(dp[1:] * dp[:-1])
            den0 += np.sum(dp ** 2)
            cs = np.concatenate([[0.0], np.cumsum(dp)])
            cs2 = np.concatenate([[0.0], np.cumsum(dp ** 2)])
            for q in QS:
                if len(dp) > q:
                    dq = cs[q:] - cs[:-q]                 # overlapping q-step changes
                    vr_num[q] += np.sum(dq ** 2)
                    # matched denominator: the 1-step squared changes INSIDE each
                    # q-window. Under a martingale E[num] = E[den] even when volatility
                    # changes over time (it does: prices calm down near 0 or 1).
                    vr_den[q] += np.sum(cs2[q:] - cs2[:-q])
        r.update(ac_num=num1, ac_den=den0)
        for q in QS:
            r[f"vr{q}_num"], r[f"vr{q}_den"] = vr_num[q], vr_den[q]
        rows.append(r)
    return pd.DataFrame(rows)


def stats_from(es):
    # Noise-corrected movement: adding 2 x first-order autocovariance removes the
    # extra movement created by i.i.d. quote noise (e.g. cent rounding); under a
    # noise-free martingale the correction term has mean zero, so it is valid.
    m_corr = es["m"].sum() + 2 * es["ac_num"].sum()
    out = dict(AL_ratio=es["m"].sum() / es["u"].sum(),
               AL_corrected=m_corr / es["u"].sum(),
               share_final_jump=es["jump"].sum() / es["m"].sum(),
               rho1=es["ac_num"].sum() / es["ac_den"].sum())
    for q in QS:
        out[f"VR({q})"] = es[f"vr{q}_num"].sum() / es[f"vr{q}_den"].sum()
    return out


def bootstrap(es, keys):
    ev = es.reset_index(drop=True)
    G = len(ev)
    draws = []
    for _ in range(B):
        idx = rng.integers(0, G, G)
        draws.append(stats_from(ev.iloc[idx]))
    draws = pd.DataFrame(draws)
    return {k: (draws[k].quantile(0.025), draws[k].quantile(0.975)) for k in keys}, draws


def run(df, label):
    es = event_sums(df)
    keys = ["AL_ratio", "AL_corrected", "rho1"] + [f"VR({q})" for q in QS]
    rows, draws_by = [], {}
    for grp in ["fed", "unemp"]:
        e = es[es.group == grp]
        point = stats_from(e)
        ci, draws = bootstrap(e, keys)
        draws_by[grp] = draws
        d = df[df.group == grp]
        rows.append(dict(sampling=label, group=grp, events=len(e), contracts=len(d),
                         share_moving=float((d.m_preclose > 0).mean()),
                         AL_ratio=point["AL_ratio"], AL_lo=ci["AL_ratio"][0], AL_hi=ci["AL_ratio"][1],
                         ALc=point["AL_corrected"], ALc_lo=ci["AL_corrected"][0],
                         ALc_hi=ci["AL_corrected"][1],
                         final_jump_share=point["share_final_jump"],
                         rho1=point["rho1"], rho1_lo=ci["rho1"][0], rho1_hi=ci["rho1"][1],
                         **{f"VR({q})": point[f"VR({q})"] for q in QS},
                         **{f"VR({q})_lo": ci[f"VR({q})"][0] for q in QS},
                         **{f"VR({q})_hi": ci[f"VR({q})"][1] for q in QS}))
    # Fed vs unemployment difference in the AL ratio (independent bootstraps)
    diff = draws_by["unemp"]["AL_corrected"].values - draws_by["fed"]["AL_corrected"].values
    return rows, dict(sampling=label, ALc_diff_unemp_minus_fed=rows[1]["ALc"] - rows[0]["ALc"],
                      lo=np.quantile(diff, 0.025), hi=np.quantile(diff, 0.975))


# ---------------------------------------------------------------------------
# Self-test: on simulated TRUE martingales the tests must say "efficient"
# ---------------------------------------------------------------------------
def selftest():
    """Simulate binary-option martingale paths (Brownian outcome, normal CDF
    price), round quotes to whole cents like Kalshi, and check AL ~ 1, VR ~ 1."""
    from scipy.stats import norm
    paths = {}
    T = 720
    for e in range(60):
        x = np.cumsum(rng.normal(0, 1 / np.sqrt(T), T + 1))   # outcome process
        for k in np.linspace(-1.2, 1.2, 9):
            tau = np.maximum(1 - np.arange(T + 1) / T, 1e-9)
            p = norm.cdf((x - k) / np.sqrt(tau))              # exact martingale
            y = int(x[-1] > k)
            p_obs = np.clip(np.round(p[:-1] * 100) / 100, 0.005, 0.995)
            paths[f"{e}_{k}"] = dict(p=p_obs, y=y, event=f"E{e}",
                                     group="fed" if e < 30 else "unemp")
    print("Self-test on simulated efficient markets (cent-rounded quotes):")
    for step, lab in [(1, "hourly"), (24, "daily")]:
        rows, _ = run(to_frame(paths, step), lab)
        for r in rows:
            print(f"  {lab:6s} {r['group']:5s}  AL={r['AL_ratio']:.2f} "
                  f"[{r['AL_lo']:.2f},{r['AL_hi']:.2f}]  AL-corrected={r['ALc']:.2f} "
                  f"[{r['ALc_lo']:.2f},{r['ALc_hi']:.2f}]  rho1={r['rho1']:+.3f}  "
                  f"VR(2)={r['VR(2)']:.2f} VR(8)={r['VR(8)']:.2f}")
    print("  -> AL should be near 1. VR below 1 / rho1 below 0 at HOURLY sampling is "
          "rounding noise; daily should be closer to 1.")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        B = 300
        selftest()
        sys.exit()
    data = Path(next((a for a in sys.argv[1:] if not a.startswith("--")), "data"))
    BP.DATA = data
    m, c = BP.load()
    pd.set_option("display.width", 250)
    all_rows, diffs = [], []
    for start_days in [30, 45]:
        paths = build_paths(m, c, start_days * 24)
        for step, lab in [(1, "hourly"), (6, "6-hourly"), (24, "daily")]:
            rows, d = run(to_frame(paths, step), f"{lab}, start T-{start_days}d")
            all_rows += rows
            diffs.append(d)
    res = pd.DataFrame(all_rows)
    res.to_csv(OUT / "efficiency_results.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT / "efficiency_fed_vs_unemp.csv", index=False)
    cols = ["sampling", "group", "events", "contracts", "AL_ratio", "AL_lo", "AL_hi", "ALc", "ALc_lo", "ALc_hi",
            "final_jump_share", "rho1", "rho1_lo", "rho1_hi", "VR(2)", "VR(2)_lo", "VR(2)_hi",
            "VR(8)", "VR(8)_lo", "VR(8)_hi"]
    print(res[cols].round(3).to_string(index=False))
    print("\nFed vs unemployment, AL ratio difference (unemp - fed):")
    print(pd.DataFrame(diffs).round(3).to_string(index=False))
