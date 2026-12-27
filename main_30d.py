"""
main_30d.py  —  The paper's main results, following the mentor's feedback:
one horizon (30 days before close), a few simple tests.

Start rule: each contract's path starts 30 days before close, or at the first
genuine two-sided quote (spread <= 10c) after that if the market opened later
or was quiet. This uses only information available at that moment, and keeps
events whose markets open less than 30 days ahead.

Tests (daily prices, counted back from the close; event bootstrap for 95% CIs):
  1. Movement test (Augenblick–Lazarus):  AL = sum d^2 / sum P0(1-P0)      (1 = efficient)
     and the path-free version sum (Y-P0)^2 / sum P0(1-P0), which is below 1
     exactly when prices show the favourite–longshot pattern.
  2. Day-to-day reversal: first-order autocorrelation of daily price changes.
  3. Price bands vs win rates (the starting prices of the same contracts).
Results are shown for the full sample (Jul 2021 – Dec 2026) and by period.

Usage: python main_30d.py [data_dir]
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_panels as BP

OUT = HERE / "output"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(20261209)
B = 2000
HB = 30 * 24          # 30 days, in hours
MAX_SPREAD = 0.10


def paths_30d(m, c):
    info = m.set_index("ticker")
    c = c[~c.event_ticker.isin(BP.EXCLUDE)]
    out = {}
    for tk, d in c.groupby("ticker"):
        close = info.at[tk, "close_time"].floor("h")
        g = pd.DataFrame({"datetime": pd.date_range(close - pd.Timedelta(hours=HB), close, freq="h")})
        book = pd.merge_asof(g, d[["datetime", "quote_type", "spread"]], on="datetime", direction="backward")
        good = ((book.quote_type == "two-sided") & (book.spread <= MAX_SPREAD)).values
        if not good.any():
            continue
        i0 = int(np.argmax(good))                         # first genuine quote in the window
        pr = d.dropna(subset=["price"])[["datetime", "price"]]
        p = pd.merge_asof(g, pr, on="datetime", direction="backward")["price"].values[i0:]
        if np.isnan(p[0]):
            continue
        # daily sampling counted back from the close
        p = p[::-1][::24][::-1]
        if np.isnan(p).any():
            p = pd.Series(p).ffill().values
        out[tk] = dict(p=p, y=int(info.at[tk, "y"]), event=info.at[tk, "event_ticker"],
                       group=info.at[tk, "group"], year=info.at[tk, "close_time"].year)
    return out


def contract_table(paths):
    rows = []
    for tk, d in paths.items():
        p, y = d["p"], d["y"]
        dp = np.diff(p)
        full = np.append(dp, y - p[-1])
        rows.append(dict(ticker=tk, event=d["event"], group=d["group"], year=d["year"],
                         p0=p[0], y=y, u=p[0] * (1 - p[0]), m=np.sum(full ** 2),
                         pf=(y - p[0]) ** 2, ac=np.sum(dp[1:] * dp[:-1]) if len(dp) > 1 else 0.0,
                         ss=np.sum(dp ** 2), days=len(p) - 1))
    return pd.DataFrame(rows)


def stats(df):
    return dict(AL=df.m.sum() / df.u.sum(),
                AL_noise_corrected=(df.m.sum() + 2 * df.ac.sum()) / df.u.sum(),
                path_free=df.pf.sum() / df.u.sum(),
                rho1=df.ac.sum() / df.ss.sum() if df.ss.sum() > 0 else np.nan)


def boot(df, keys=("AL", "AL_noise_corrected", "path_free", "rho1")):
    ev = df.groupby("event")[["m", "u", "pf", "ac", "ss"]].sum()
    G = len(ev); arr = ev.values
    idx = rng.integers(0, G, (B, G))
    s = arr[idx].sum(1)                      # B x 5
    draws = {"AL": s[:, 0] / s[:, 1], "AL_noise_corrected": (s[:, 0] + 2 * s[:, 3]) / s[:, 1],
             "path_free": s[:, 2] / s[:, 1], "rho1": s[:, 3] / s[:, 4]}
    return {k: (np.nanquantile(draws[k], .025), np.nanquantile(draws[k], .975)) for k in keys}


def bands(df):
    edges = [0, .10, .25, .50, .75, .90, 1.0001]
    labs = ["<10c", "10-25c", "25-50c", "50-75c", "75-90c", ">90c"]
    b = pd.cut(df.p0, edges, labels=labs, right=False)
    return (df.groupby([df.group, b], observed=True)
              .agg(contracts=("y", "size"), events=("event", "nunique"),
                   avg_price=("p0", "mean"), win_rate=("y", "mean")).round(3))


if __name__ == "__main__":
    BP.DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    m, c = BP.load()
    df = contract_table(paths_30d(m, c))
    # keep contracts whose starting price is not at the 1c floor / 99c cap
    main = df[df.p0.between(0.03, 0.97)]
    df.to_csv(OUT / "main30_contracts.csv", index=False)
    pd.set_option("display.width", 220)
    rows = []
    for period, sel in [("Jul 2021 - Dec 2026 (all)", lambda d: d),
                        ("2021-2022", lambda d: d[d.year <= 2022]),
                        ("2023-2026", lambda d: d[d.year >= 2023])]:
        for grp in ["fed", "unemp"]:
            d = sel(main[main.group == grp])
            if d.event.nunique() < 3:
                continue
            st, ci = stats(d), boot(d)
            rows.append(dict(period=period, group=grp, events=d.event.nunique(), contracts=len(d),
                             **{k: round(v, 3) for k, v in st.items()},
                             **{f"{k}_ci": f"[{ci[k][0]:.2f}, {ci[k][1]:.2f}]" for k in ci}))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "main30_results.csv", index=False)
    print("MAIN RESULTS, 30 days, daily prices, contracts starting at 3-97c, 95% event-bootstrap CIs\n")
    print(R[["period", "group", "events", "contracts", "AL", "AL_ci", "AL_noise_corrected",
             "AL_noise_corrected_ci", "path_free", "path_free_ci", "rho1", "rho1_ci"]].to_string(index=False))
    print("\nPRICE BANDS vs WIN RATES (starting prices, full sample)\n")
    print(bands(main).to_string())
    bands(main).to_csv(OUT / "main30_bands.csv")

    # Difference between markets (unemployment minus Fed): events resampled separately within each market
    rngd = np.random.default_rng(20261209)
    def draws(d):
        ev = d.groupby("event")[["m", "u", "pf"]].sum().values
        s = ev[rngd.integers(0, len(ev), (B, len(ev)))].sum(1)
        return s[:, 0] / s[:, 1], s[:, 2] / s[:, 1]
    F, U = main[main.group == "fed"], main[main.group == "unemp"]
    (fa, fp), (ua, up) = draws(F), draws(U)
    print("\nDIFFERENCE, unemployment minus Fed (full sample)\n")
    for lab, est, dd in [("AL (movement score)", stats(U)["AL"] - stats(F)["AL"], ua - fa),
                         ("path-free score", stats(U)["path_free"] - stats(F)["path_free"], up - fp)]:
        print(f"  {lab:<22} {est:+.3f}  95% CI [{np.quantile(dd, .025):+.2f}, {np.quantile(dd, .975):+.2f}]  "
              f"share of draws <= 0: {np.mean(dd <= 0):.3f}")
