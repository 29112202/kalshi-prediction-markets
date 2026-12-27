"""
build_panels.py  —  Phase 2a: fixed-horizon snapshot panels + first calibration look

For each contract and horizon h (hours before close), take the LAST quote
observed at or before (close - h). Kalshi only sends a candle in hours where
something happened, so the last quote is carried forward; its age is recorded.

Price used:
  * both sides quoted                -> midpoint
  * only an ask, and ask <= 3c       -> ask/2      (price is between 0 and the ask)
  * only a bid,  and bid >= 97c      -> (1+bid)/2  (price is between the bid and 1)
  * any other one-sided book         -> no price (a lone 99c ask with no bids says
                                        nothing except that nobody wants YES)
Main calibration sample: 0.03 <= price <= 0.97 (removes 1c-floor artefact,
see data-checks-and-decisions.md). Excluded events: KXU3-25SEP, KXU3-25OCT.

Usage: python build_panels.py [data_dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from power_simulation import logit_fit, cluster_vcov  # same estimators

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)
HORIZONS = {"T-1d": 24, "T-7d": 168, "T-14d": 336}
EXCLUDE = {"KXU3-25SEP", "KXU3-25OCT"}
LO, HI = 0.03, 0.97


def load():
    m = pd.read_csv(DATA / "markets.csv")
    m["k"] = m["ticker"].str.extract(r"-T([0-9.]+)$")[0].astype(float)
    m["close_time"] = pd.to_datetime(m["close_time"], utc=True)
    c = pd.read_csv(DATA / "candles.csv")
    c["datetime"] = pd.to_datetime(c["datetime"], utc=True)
    bid = c["bid_close"].where((c["bid_close"] > 0) & (c["bid_close"] < 1))
    ask = c["ask_close"].where((c["ask_close"] > 0) & (c["ask_close"] < 1))
    # A one-sided book only BOUNDS the price: an ask alone says price <= ask,
    # a bid alone says price >= bid. That is informative only at the extremes:
    #   ask-only with ask <= 3c  -> price is in [0, ask]  -> use ask/2
    #   bid-only with bid >= 97c -> price is in [bid, 1]  -> use (1+bid)/2
    # Any other one-sided quote (e.g. a lone 99c ask, no bids) is uninformative -> NaN.
    two = bid.notna() & ask.notna()
    c["price"] = np.select(
        [two, ask.notna() & bid.isna() & (ask <= LO), bid.notna() & ask.isna() & (bid >= HI)],
        [(bid + ask) / 2, ask / 2, (1 + bid) / 2], np.nan)
    c["quote_type"] = np.select([bid.notna() & ask.notna(), bid.notna(), ask.notna()],
                                ["two-sided", "bid only", "ask only"], "none")
    return m, c.sort_values(["ticker", "datetime"])


def snapshot(m, c, hours):
    cut = m.set_index("ticker")["close_time"] - pd.Timedelta(hours=hours)
    c = c.join(cut.rename("cut"), on="ticker")
    c = c[(c["datetime"] <= c["cut"]) & (c["quote_type"] != "none")]
    # the LAST book state decides; if it is uninformative, the contract has no price
    last = c.groupby("ticker").tail(1)
    last = last.assign(age_hours=(last["cut"] - last["datetime"]).dt.total_seconds() / 3600)
    keep = ["ticker", "price", "quote_type", "spread", "age_hours", "volume"]
    s = m.merge(last[keep], on="ticker", how="left")
    return s[~s["event_ticker"].isin(EXCLUDE)]


def calib(df):
    """Logistic calibration: logit P(Y=1) = a + b logit(price); event-clustered SEs."""
    lp = np.log(df["price"] / (1 - df["price"])).values
    X = np.column_stack([np.ones_like(lp), lp])
    y = df["y"].values.astype(float)
    g = df["event_ticker"].astype("category").cat.codes.values
    beta, mu, H = logit_fit(X, y)
    V, G = cluster_vcov(X, y, mu, H, g)
    se = np.sqrt(np.diag(V))
    tcrit = stats.t.ppf(0.975, G - 1)
    t1 = (beta[1] - 1) / se[1]
    # joint Wald test of (a, b) = (0, 1)
    d = beta - np.array([0.0, 1.0])
    W = d @ np.linalg.solve(V, d)
    return dict(n=len(df), events=G, alpha=beta[0], beta=beta[1],
                beta_lo=beta[1] - tcrit * se[1], beta_hi=beta[1] + tcrit * se[1],
                p_beta1=2 * stats.t.sf(abs(t1), G - 1),
                p_joint=stats.f.sf(W / 2, 2, G - 1),
                brier=np.mean((df["price"] - df["y"]) ** 2))


def buckets(df):
    edges = [0, 0.03, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 1.0001]
    labs = ["<3c", "3-10c", "10-25c", "25-50c", "50-75c", "75-90c", "90-97c", ">97c"]
    b = pd.cut(df["price"], edges, labels=labs, right=False)
    return (df.groupby([df["group"], b], observed=True)
              .agg(contracts=("y", "size"), avg_price=("price", "mean"), win_rate=("y", "mean"))
              .round(3))


if __name__ == "__main__":
    m, c = load()
    rows, allsnaps = [], []
    for name, h in HORIZONS.items():
        s = snapshot(m, c, h).assign(horizon=name)
        allsnaps.append(s)
        have = s.dropna(subset=["price"])
        for grp in ["fed", "unemp"]:
            for sample, d in [("3-97c (main)", have[have.price.between(LO, HI)]),
                              ("all prices", have.assign(price=have.price.clip(0.005, 0.995)))]:
                d = d[d.group == grp]
                if d["event_ticker"].nunique() >= 5:
                    rows.append(dict(horizon=name, group=grp, sample=sample, **calib(d)))
    panels = pd.concat(allsnaps)
    panels.to_csv(OUT / "snapshot_panels.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "calibration_first_look.csv", index=False)

    pd.set_option("display.width", 200)
    t1 = panels[panels.horizon == "T-7d"].dropna(subset=["price"])
    print("Coverage at T-7d:", t1.groupby("group").agg(
        contracts=("ticker", "size"), events=("event_ticker", "nunique"),
        median_quote_age_h=("age_hours", "median")).to_string(), "\n")
    print("Quote types at T-7d:\n", pd.crosstab(t1.group, t1.quote_type), "\n")
    print("Price buckets at T-7d (avg price vs how often it actually paid out):")
    print(buckets(t1).to_string(), "\n")
    print("Calibration regressions (beta > 1 = favourite-longshot bias):")
    print(res.round(3).to_string(index=False))
