"""
profitability.py  —  Phase 3: economic significance (does any pattern pay after costs?)

Costs (Kalshi fee schedule, effective 7 Jul 2026; KXFED and KXU3 multiplier 1/1):
  taker fee per contract = 0.07 * P * (1 - P), rounded up (we assume orders of
  100 contracts so rounding is negligible; a 1-contract order would round up to
  a whole cent, which is reported as a worst case). No fee for holding to
  settlement. The same 0.07 rate is in Kalshi's CFTC fee filing of September 2022; rates before then are unconfirmed (limitation).
  Buying YES costs the ASK; buying NO costs (1 - BID); selling YES receives the BID.

Strategies (all use only information available at the time of the trade):
  A. "Buy the favourite" h days before close, hold to settlement.
  B. Favourite–longshot returns: at a fixed horizon, the return to buying each
     side (YES at the ask, NO at 1-bid), grouped by that side's price.
  C. "Bet on reversal": after a daily midpoint move of at least 2c, take the
     opposite side at the quoted price and close one day later at the quoted price.
     Reported gross (mid to mid), after the spread, and after spread + fees.

Inference: means with event-cluster bootstrap 95% CIs (resampling whole
events). With ~30 events these intervals are somewhat too narrow (see the
independent review), so treat borderline results with caution.

Usage: python profitability.py [data_dir]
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
EXCLUDE = BP.EXCLUDE
B = 2000
rng = np.random.default_rng(20261110)


def fee(p):
    """Kalshi taker fee per contract, in dollars (100-contract orders)."""
    return 0.07 * p * (1 - p)


def fee_1(p):
    """Worst case: a single contract, fee rounded up to the next cent."""
    return np.ceil(np.round(0.07 * p * (1 - p) * 100, 9)) / 100


def cluster_ci(values, events):
    """Mean and event-cluster bootstrap 95% CI of the per-trade mean."""
    df = pd.DataFrame({"v": values, "e": events}).dropna()
    if df.empty:
        return np.nan, np.nan, np.nan, 0, 0
    g = df.groupby("e")["v"].agg(["sum", "count"])
    s, n = g["sum"].values, g["count"].values
    G = len(g)
    idx = rng.integers(0, G, (B, G))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return s.sum() / n.sum(), np.quantile(boot, .025), np.quantile(boot, .975), len(df), G


# ---------------------------------------------------------------------------
# Quotes on a regular hourly grid (bid/ask carried forward from the last candle)
# ---------------------------------------------------------------------------
def quote_grid(m, c, hours_back):
    info = m.set_index("ticker")
    c = c[~c["event_ticker"].isin(EXCLUDE)]
    bid = c["bid_close"].where((c["bid_close"] > 0) & (c["bid_close"] < 1))
    ask = c["ask_close"].where((c["ask_close"] > 0) & (c["ask_close"] < 1))
    c = c.assign(bid=bid, ask=ask)
    out = {}
    for tk, d in c.groupby("ticker"):
        close = info.at[tk, "close_time"].floor("h")
        grid = pd.DataFrame({"datetime": pd.date_range(close - pd.Timedelta(hours=hours_back),
                                                       close, freq="h")})
        q = pd.merge_asof(grid, d[["datetime", "bid", "ask"]], on="datetime", direction="backward")
        out[tk] = dict(bid=q["bid"].values, ask=q["ask"].values, y=int(info.at[tk, "y"]),
                       event=info.at[tk, "event_ticker"], group=info.at[tk, "group"])
    return out


def at_horizon(grid, h_hours, hours_back):
    """Two-sided quote h hours before close, one row per contract."""
    i = hours_back - h_hours
    rows = []
    for tk, g in grid.items():
        b, a = g["bid"][i], g["ask"][i]
        if np.isnan(b) or np.isnan(a) or a < b:
            continue
        rows.append(dict(ticker=tk, event=g["event"], group=g["group"], y=g["y"],
                         bid=b, ask=a, mid=(a + b) / 2, spread=a - b))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# A. Buy the favourite and hold to settlement
# ---------------------------------------------------------------------------
def favourite_strategy(snap, max_spread=0.10, lo=0.5, hi=0.97):
    s = snap[snap.spread <= max_spread].copy()
    yes_fav = s["mid"] >= 0.5
    s["price"] = np.where(yes_fav, s["ask"], 1 - s["bid"])          # cost of the favourite side
    s["fav_mid"] = np.where(yes_fav, s["mid"], 1 - s["mid"])
    s["won"] = np.where(yes_fav, s["y"], 1 - s["y"])
    s = s[(s.fav_mid > lo) & (s.fav_mid <= hi)]                      # a real favourite, not a sure thing
    s["gross"] = s["won"] - s["price"]
    s["net"] = s["gross"] - fee(s["price"])
    s["net_1"] = s["gross"] - fee_1(s["price"])
    return s


# ---------------------------------------------------------------------------
# B. Favourite–longshot returns by price of the side bought
# ---------------------------------------------------------------------------
def flb_returns(snap, max_spread=0.10):
    s = snap[snap.spread <= max_spread]
    yes = pd.DataFrame(dict(event=s.event, group=s.group, price=s.ask, payoff=s.y))
    no = pd.DataFrame(dict(event=s.event, group=s.group, price=1 - s.bid, payoff=1 - s.y))
    pos = pd.concat([yes, no])
    pos = pos[(pos.price > 0) & (pos.price < 1)]
    pos["net"] = pos.payoff - pos.price - fee(pos.price)
    pos["net_per_dollar"] = pos["net"] / pos.price
    edges = [0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0]
    labs = ["<10c", "10-25c", "25-50c", "50-75c", "75-90c", ">90c"]
    pos["bucket"] = pd.cut(pos.price, edges, labels=labs)
    return pos


# ---------------------------------------------------------------------------
# C. Bet on reversal of yesterday's move, hold one day
# ---------------------------------------------------------------------------
def reversal_trades(grid, hours_back, step=24, min_move=0.02):
    rows = []
    for tk, g in grid.items():
        b = g["bid"][::-1][::step][::-1]
        a = g["ask"][::-1][::step][::-1]
        ok = ~np.isnan(b) & ~np.isnan(a) & (a >= b)
        mid = np.where(ok, (a + b) / 2, np.nan)
        # day t-1 -> t move gives the signal; trade at t; exit at t+1 (before close)
        for t in range(1, len(mid) - 1):
            if not (ok[t - 1] and ok[t] and ok[t + 1]):
                continue
            move = mid[t] - mid[t - 1]
            if abs(move) < min_move:
                continue
            if move < 0:   # price fell: bet it recovers -> buy YES at ask, sell at next bid
                gross = mid[t + 1] - mid[t]
                after_spread = b[t + 1] - a[t]
                fees = fee(a[t]) + fee(b[t + 1])
            else:          # price rose: bet it falls -> buy NO at 1-bid, sell NO at 1-ask next day
                gross = mid[t] - mid[t + 1]
                after_spread = (1 - a[t + 1]) - (1 - b[t])
                fees = fee(1 - b[t]) + fee(1 - a[t + 1])
            rows.append(dict(ticker=tk, event=g["event"], group=g["group"], move=move,
                             gross=gross, after_spread=after_spread, net=after_spread - fees,
                             spread_paid=(a[t] - b[t] + a[t + 1] - b[t + 1]) / 2))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    BP.DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    m, c = BP.load()
    HB = 45 * 24
    grid = quote_grid(m, c, HB)
    pd.set_option("display.width", 220)
    lines = []

    def show(title, df):
        print("\n" + title); print(df.to_string(index=False)); lines.append((title, df))

    # A. Favourite strategy
    rows = []
    for h_days in [30, 14, 7, 1]:
        snap = at_horizon(grid, h_days * 24, HB)
        for grp in ["fed", "unemp"]:
            s = favourite_strategy(snap[snap.group == grp])
            for col, lab in [("gross", "before fees"), ("net", "after fees (100-lot)"),
                             ("net_1", "after fees (1 contract)")]:
                mu, lo, hi, n, G = cluster_ci(s[col], s.event)
                rows.append(dict(horizon=f"T-{h_days}d", group=grp, measure=lab, trades=n, events=G,
                                 avg_cost=round(s.price.mean(), 3) if n else np.nan,
                                 win_rate=round(s.won.mean(), 3) if n else np.nan,
                                 profit_per_contract=mu, ci_lo=lo, ci_hi=hi))
    A = pd.DataFrame(rows).round(4)
    show("A. BUY THE FAVOURITE (priced 50-97c, spread <=10c), HOLD TO SETTLEMENT — $ profit per contract", A)

    # B. FLB returns by price bucket
    rows = []
    for h_days, grp in [(7, "unemp"), (30, "unemp"), (30, "fed"), (7, "fed")]:
        pos = flb_returns(at_horizon(grid, h_days * 24, HB).query("group == @grp"))
        for bk, d in pos.groupby("bucket", observed=True):
            mu, lo, hi, n, G = cluster_ci(d.net_per_dollar, d.event)
            rows.append(dict(horizon=f"T-{h_days}d", group=grp, price_of_side_bought=bk, positions=n,
                             events=G, win_rate=round(d.payoff.mean(), 3), avg_price=round(d.price.mean(), 3),
                             net_return_per_dollar=mu, ci_lo=lo, ci_hi=hi))
    Bt = pd.DataFrame(rows).round(3)
    show("B. FAVOURITE-LONGSHOT: net return per $1 staked, by price of the side bought (after spread + fees)", Bt)

    # C. Reversal strategy
    tr = reversal_trades(grid, HB)
    rows = []
    for grp in ["fed", "unemp"]:
        d = tr[tr.group == grp]
        for col, lab in [("gross", "gross (mid to mid)"), ("after_spread", "after spread"),
                         ("net", "after spread + fees")]:
            mu, lo, hi, n, G = cluster_ci(d[col], d.event)
            rows.append(dict(group=grp, measure=lab, trades=n, events=G,
                             avg_half_spread=round(d.spread_paid.mean(), 4) if n else np.nan,
                             profit_per_contract=mu, ci_lo=lo, ci_hi=hi))
    C = pd.DataFrame(rows).round(4)
    show("C. BET ON REVERSAL OF A >=2c DAILY MOVE, HOLD 1 DAY — $ profit per contract", C)

    A.to_csv(OUT / "profit_favourite.csv", index=False)
    Bt.to_csv(OUT / "profit_flb_buckets.csv", index=False)
    C.to_csv(OUT / "profit_reversal.csv", index=False)
