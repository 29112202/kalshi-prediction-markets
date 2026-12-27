"""
kalshi_ingest.py  —  Phase 1: data collection (Kalshi prediction-markets project)
==========================================================================

What it does
------------
1. Records Kalshi's historical cutoff (for reproducibility).
2. Builds an INVENTORY of every settled market in each series
   (Fed funds rate and unemployment), from both the live and the
   historical endpoints, with paging.
3. Downloads HOURLY candlesticks for each market over a fixed window
   before its close, routing each market to the live or historical
   endpoint according to WHEN IT SETTLED (not the query dates).
4. Saves tidy CSVs:
      data/markets.csv   one row per contract (strike), with result, strikes, event
      data/candles.csv   one row per contract-hour: bid, ask, midpoint, last trade, volume
      data/manifest.json cutoff, retrieval time, series, counts, failures

It does NOT drop or filter anything. Filtering rules are applied later,
in the analysis scripts, so they can be reported and varied.

How to run (on your own computer)
---------------------------------
    pip install requests pandas
    python kalshi_ingest.py --selftest          # offline parsing check, no internet
    python kalshi_ingest.py --inventory-only     # step 1: list markets, check counts
    python kalshi_ingest.py                      # step 2: full download

Market data endpoints are public: no API key is needed.

API facts this script relies on (checked against docs.kalshi.com, Nov 2026)
-------------------------------------------------------------------------
* Base URL: https://api.elections.kalshi.com/trade-api/v2
* Prices are fixed-point DOLLAR STRINGS, e.g. "0.5600" (not integer cents).
* Candle fields: end_period_ts, yes_bid{open,low,high,close},
  yes_ask{...}, price{open,low,high,close,mean,previous} (null if no trade),
  volume, open_interest (strings).
* Markets that settled before GET /historical/cutoff -> market_settled_ts
  must be fetched from /historical/markets and
  /historical/markets/{ticker}/candlesticks.
* Older Fed events used the series "FED" (e.g. FED-25MAY); newer ones use
  "KXFED". Both are queried. Check the printed inventory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

try:
    import requests
except ImportError:  # allows --selftest without requests
    requests = None

BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# Series to collect. Edit here if the inventory shows other names.
SERIES = {
    "fed": ["KXFED", "FED"],
    "unemp": ["KXU3", "U3"],
}

# Window of hourly data to pull before each market's close (days).
# Generous on purpose: the analysis chooses its own horizons later.
LOOKBACK_DAYS = {"fed": 60, "unemp": 45}

# Only events that settled in this range are kept.
START_DATE = "2021-07-01"   # Kalshi launched July 2021 (extended from 2023-01-01 on 9 Dec 2026)
END_DATE = None  # None = up to today

PERIOD_MINUTES = 60
MAX_CANDLES_PER_CALL = 4000  # stay well under any server-side cap
SLEEP_BETWEEN_CALLS = 0.15   # be polite; Kalshi rate-limits
TIMEOUT = 30

OUT_DIR = Path("data")


# --------------------------------------------------------------------------
# HTTP helper with retries
# --------------------------------------------------------------------------
class Client:
    def __init__(self, base_url: str = BASE_URL):
        self.base = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"accept": "application/json",
                                     "user-agent": "kalshi-research-project"})

    def get(self, path: str, params: dict | None = None, retries: int = 5):
        url = f"{self.base}{path}"
        for attempt in range(retries):
            try:
                r = self.session.get(url, params=params, timeout=TIMEOUT)
            except requests.RequestException as e:
                wait = 2 ** attempt
                print(f"  network error ({e}); retrying in {wait}s")
                time.sleep(wait)
                continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = 2 ** attempt
                print(f"  HTTP {r.status_code} on {path}; retrying in {wait}s")
                time.sleep(wait)
                continue
            if r.status_code == 404:
                return None
            r.raise_for_status()
            time.sleep(SLEEP_BETWEEN_CALLS)
            return r.json()
        raise RuntimeError(f"Gave up on {url} after {retries} attempts")


# --------------------------------------------------------------------------
# Parsing helpers (pure functions: tested offline by --selftest)
# --------------------------------------------------------------------------
def to_float(x):
    """Kalshi sends numbers as strings like "0.5600"; None stays None."""
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_ts(x):
    """ISO date-time string -> pandas UTC Timestamp (or NaT)."""
    if not x:
        return pd.NaT
    return pd.to_datetime(x, utc=True)


def parse_market(m: dict, group: str, series: str, source: str) -> dict:
    """One market object -> one flat row."""
    return {
        "group": group,                       # 'fed' or 'unemp'
        "series_ticker": series,
        "event_ticker": m.get("event_ticker"),
        "ticker": m.get("ticker"),
        "title": m.get("title") or m.get("subtitle"),
        "strike_type": m.get("strike_type"),
        "floor_strike": to_float(m.get("floor_strike")),
        "cap_strike": to_float(m.get("cap_strike")),
        "result": m.get("result"),            # 'yes' / 'no' / '' / 'scalar'
        "y": {"yes": 1, "no": 0}.get(m.get("result")),
        "open_time": parse_ts(m.get("open_time")),
        "close_time": parse_ts(m.get("close_time")),
        "settlement_ts": parse_ts(m.get("settlement_ts")),
        "status": m.get("status"),
        "last_price": to_float(m.get("last_price_dollars")),
        "source": source,                     # 'live' or 'historical'
    }


def price_field(d: dict, name: str):
    """Read a price from a candle sub-object, in DOLLARS.

    The two endpoints label prices differently (bug found 10 Nov 2026 by the
    independent review: every live-endpoint candle came back with no prices):
      * historical endpoint: "close": "0.5600"            (dollar string)
      * live endpoint:       "close_dollars": "0.5600", and possibly
                             "close": 56                   (integer cents)
    Prefer the *_dollars field; otherwise use the plain field, treating a
    number (not a string) as integer cents.
    """
    v = d.get(f"{name}_dollars")
    if v is not None and v != "":
        return to_float(v)
    v = d.get(name)
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v / 100.0          # integer cents
    return to_float(v)            # dollar string


def count_field(c: dict, name: str):
    """Volume / open interest: plain field, or the fixed-point *_fp variant."""
    v = c.get(name)
    if v is None or v == "":
        v = c.get(f"{name}_fp")
    return to_float(v)


def parse_candles(payload: dict, ticker: str) -> pd.DataFrame:
    """Candlestick response -> tidy DataFrame, one row per hour.

    Keeps bid/ask closes (for the midpoint) and the trade close separately.
    Trade prices are null in hours with no trades; that is kept as NaN,
    never forward-filled here.
    """
    rows = []
    for c in (payload or {}).get("candlesticks", []) or []:
        bid = c.get("yes_bid") or {}
        ask = c.get("yes_ask") or {}
        px = c.get("price") or {}
        rows.append({
            "ticker": ticker,
            "end_period_ts": c.get("end_period_ts"),
            "bid_close": price_field(bid, "close"),
            "ask_close": price_field(ask, "close"),
            "trade_close": price_field(px, "close"),
            "trade_mean": price_field(px, "mean"),
            "volume": count_field(c, "volume"),
            "open_interest": count_field(c, "open_interest"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["datetime"] = pd.to_datetime(df["end_period_ts"], unit="s", utc=True)

    # Midpoint only when BOTH sides are real quotes. Kalshi reports an empty
    # side as 0 (no bid) or 1 (no ask); treat those as missing.
    bid_ok = df["bid_close"].between(0, 1, inclusive="neither")
    ask_ok = df["ask_close"].between(0, 1, inclusive="neither")
    both = bid_ok & ask_ok & (df["ask_close"] >= df["bid_close"])
    df["mid"] = ((df["bid_close"] + df["ask_close"]) / 2).where(both)
    df["spread"] = (df["ask_close"] - df["bid_close"]).where(both)
    df["two_sided"] = both
    return df.sort_values("datetime").reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 1: cutoff + inventory
# --------------------------------------------------------------------------
def get_cutoff(client: Client) -> dict:
    data = client.get("/historical/cutoff") or {}
    print(f"Historical cutoff: {data}")
    return data


def list_markets(client: Client, path: str, series: str) -> list[dict]:
    """Page through /markets or /historical/markets for one series."""
    out, cursor = [], None
    while True:
        params = {"series_ticker": series, "limit": 1000}
        if path == "/markets":
            params["status"] = "settled"
        if cursor:
            params["cursor"] = cursor
        data = client.get(path, params)
        if not data:
            break
        batch = data.get("markets", []) or []
        out.extend(batch)
        cursor = data.get("cursor")
        if not cursor or not batch:
            break
    return out


def build_inventory(client: Client) -> pd.DataFrame:
    rows = []
    for group, series_list in SERIES.items():
        for series in series_list:
            for path, source in [("/historical/markets", "historical"),
                                 ("/markets", "live")]:
                mk = list_markets(client, path, series)
                print(f"  {group:5s} {series:6s} {source:10s}: {len(mk)} markets")
                rows += [parse_market(m, group, series, source) for m in mk]
    inv = pd.DataFrame(rows)
    if inv.empty:
        return inv

    # The same market can appear in both lists around the cutoff: keep one.
    inv = (inv.sort_values("source")              # 'historical' before 'live'
              .drop_duplicates("ticker", keep="first"))

    # Keep settled YES/NO markets in the date range.
    inv = inv[inv["y"].notna()]
    ref = inv["settlement_ts"].fillna(inv["close_time"])
    inv = inv[ref >= pd.Timestamp(START_DATE, tz="UTC")]
    if END_DATE:
        inv = inv[ref <= pd.Timestamp(END_DATE, tz="UTC")]
    inv["y"] = inv["y"].astype(int)
    return inv.sort_values(["group", "close_time", "ticker"]).reset_index(drop=True)


def summarise_inventory(inv: pd.DataFrame) -> pd.DataFrame:
    s = (inv.groupby(["group", "series_ticker"])
            .agg(events=("event_ticker", "nunique"),
                 contracts=("ticker", "count"),
                 first_close=("close_time", "min"),
                 last_close=("close_time", "max"))
            .reset_index())
    per_event = inv.groupby(["group", "event_ticker"]).size()
    s2 = per_event.groupby("group").describe()[["mean", "min", "max"]]
    print("\nINVENTORY SUMMARY")
    print(s.to_string(index=False))
    print("\nStrikes per event (by group):")
    print(s2.round(1).to_string())
    # Events whose outcomes look odd (all YES or all NO across the ladder)
    flags = inv.groupby("event_ticker")["y"].agg(["sum", "count"])
    odd = flags[(flags["sum"] == 0) | (flags["sum"] == flags["count"])]
    if len(odd):
        print(f"\nNote: {len(odd)} events have every strike settling the same way "
              "(possible for ladders, but worth checking):")
        print(odd.head(20).to_string())
    return s


# --------------------------------------------------------------------------
# Step 2: candles
# --------------------------------------------------------------------------
def fetch_candles_for_market(client: Client, row, cutoff_ts: int) -> pd.DataFrame:
    close = row["close_time"]
    end_ts = int(close.timestamp()) + 3600
    start = close - timedelta(days=LOOKBACK_DAYS[row["group"]])
    if pd.notna(row["open_time"]):
        start = max(start, row["open_time"])
    start_ts = int(start.timestamp())

    settled = row["settlement_ts"] if pd.notna(row["settlement_ts"]) else close
    historical = int(settled.timestamp()) < cutoff_ts
    if historical:
        path = f"/historical/markets/{row['ticker']}/candlesticks"
    else:
        path = f"/series/{row['series_ticker']}/markets/{row['ticker']}/candlesticks"

    frames, step = [], MAX_CANDLES_PER_CALL * PERIOD_MINUTES * 60
    s = start_ts
    while s < end_ts:
        e = min(s + step, end_ts)
        params = {"start_ts": s, "end_ts": e, "period_interval": PERIOD_MINUTES}
        data = client.get(path, params)
        if data is None and not historical:   # fell behind the cutoff mid-run
            data = client.get(f"/historical/markets/{row['ticker']}/candlesticks", params)
        frames.append(parse_candles(data, row["ticker"]))
        s = e
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).drop_duplicates("end_period_ts")
    df["event_ticker"] = row["event_ticker"]
    df["group"] = row["group"]
    df["hours_to_close"] = (close - df["datetime"]).dt.total_seconds() / 3600
    return df


def run(inventory_only: bool):
    if requests is None:
        sys.exit("Please `pip install requests` first.")
    OUT_DIR.mkdir(exist_ok=True)
    client = Client()
    retrieved = datetime.now(timezone.utc).isoformat()

    cutoff = get_cutoff(client)
    cutoff_ts = int(pd.Timestamp(cutoff.get("market_settled_ts")).timestamp()) \
        if isinstance(cutoff.get("market_settled_ts"), str) \
        else int(cutoff.get("market_settled_ts") or 0)

    print("\nBuilding market inventory...")
    inv = build_inventory(client)
    if inv.empty:
        sys.exit("No markets found. Check the series names in SERIES.")
    inv.to_csv(OUT_DIR / "markets.csv", index=False)
    summary = summarise_inventory(inv)

    manifest = {
        "retrieved_utc": retrieved,
        "base_url": BASE_URL,
        "cutoff_response": cutoff,
        "series": SERIES,
        "lookback_days": LOOKBACK_DAYS,
        "date_range": [START_DATE, END_DATE],
        "inventory": json.loads(summary.to_json(orient="records", date_format="iso")),
    }

    if inventory_only:
        (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
        print("\nInventory saved to data/markets.csv. Check the counts, then run "
              "without --inventory-only.")
        return

    print(f"\nDownloading hourly candles for {len(inv)} contracts...")
    out_path = OUT_DIR / "candles.csv"
    done = set()
    if out_path.exists():                      # resume support
        old = pd.read_csv(out_path)
        # A contract whose rows have NO bid and NO ask anywhere was downloaded
        # with the old (buggy) live-endpoint parser: drop it and fetch it again.
        has_quote = old.groupby("ticker")[["bid_close", "ask_close"]].apply(
            lambda d: d.notna().any().any())
        empty = set(has_quote[~has_quote].index)
        if empty:
            print(f"  re-downloading {len(empty)} contracts that have no prices "
                  "(fixed live-endpoint parsing)")
            old[~old["ticker"].isin(empty)].to_csv(out_path, index=False)
        done = set(has_quote[has_quote].index)
        print(f"  resuming: {len(done)} contracts already downloaded")
    failures = []
    for i, row in inv.iterrows():
        if row["ticker"] in done:
            continue
        try:
            df = fetch_candles_for_market(client, row, cutoff_ts)
        except Exception as e:                 # log and continue
            failures.append({"ticker": row["ticker"], "error": str(e)})
            print(f"  [{i+1}/{len(inv)}] {row['ticker']}: FAILED ({e})")
            continue
        if df.empty:
            failures.append({"ticker": row["ticker"], "error": "no candles"})
        else:
            df.to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
        if (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(inv)}] done")

    manifest["failures"] = failures
    manifest["n_contracts_with_candles"] = int(
        pd.read_csv(out_path, usecols=["ticker"])["ticker"].nunique()) if out_path.exists() else 0
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(f"\nFinished. {len(failures)} failures logged in data/manifest.json.")


# --------------------------------------------------------------------------
# Offline self-test: checks parsing on responses shaped like Kalshi's docs
# --------------------------------------------------------------------------
def selftest():
    market = {
        "ticker": "KXU3-25JUL-T4.2", "event_ticker": "KXU3-25JUL",
        "result": "yes", "strike_type": "greater", "floor_strike": 4.2,
        "cap_strike": None, "open_time": "2025-07-05T14:00:00Z",
        "close_time": "2025-08-01T12:25:00Z",
        "settlement_ts": "2025-08-01T13:00:00Z", "last_price_dollars": "0.9900",
    }
    r = parse_market(market, "unemp", "KXU3", "historical")
    assert r["y"] == 1 and r["floor_strike"] == 4.2 and r["last_price"] == 0.99

    payload = {"ticker": "KXU3-25JUL-T4.2", "candlesticks": [
        # normal two-sided hour with a trade
        {"end_period_ts": 1753999200,
         "yes_bid": {"open": "0.40", "low": "0.40", "high": "0.42", "close": "0.41"},
         "yes_ask": {"open": "0.45", "low": "0.44", "high": "0.46", "close": "0.45"},
         "price": {"open": "0.43", "low": "0.43", "high": "0.44", "close": "0.44",
                   "mean": "0.435", "previous": "0.42"},
         "volume": "120.00", "open_interest": "5000.00"},
        # no trades: price fields null, quotes still present
        {"end_period_ts": 1754002800,
         "yes_bid": {"open": "0.41", "low": "0.41", "high": "0.41", "close": "0.41"},
         "yes_ask": {"open": "0.45", "low": "0.45", "high": "0.45", "close": "0.45"},
         "price": {"open": None, "low": None, "high": None, "close": None,
                   "mean": None, "previous": "0.44"},
         "volume": "0.00", "open_interest": "5000.00"},
        # one-sided book: no bid (reported as 0) -> midpoint must be missing
        {"end_period_ts": 1754006400,
         "yes_bid": {"open": "0", "low": "0", "high": "0", "close": "0"},
         "yes_ask": {"open": "0.02", "low": "0.02", "high": "0.02", "close": "0.02"},
         "price": {"open": None, "low": None, "high": None, "close": None,
                   "mean": None, "previous": None},
         "volume": "0.00", "open_interest": "10.00"},
    ]}
    df = parse_candles(payload, "KXU3-25JUL-T4.2")
    assert len(df) == 3
    assert abs(df.loc[0, "mid"] - 0.43) < 1e-12 and abs(df.loc[0, "spread"] - 0.04) < 1e-12
    assert pd.isna(df.loc[1, "trade_close"]) and abs(df.loc[1, "mid"] - 0.43) < 1e-12
    assert pd.isna(df.loc[2, "mid"]) and not df.loc[2, "two_sided"]
    assert parse_candles({}, "x").empty
    # live-endpoint format: *_dollars strings and/or integer cents (bug fix 10 Nov)
    live = {"candlesticks": [
        {"end_period_ts": 1754006400,
         "yes_bid": {"close": 41, "close_dollars": "0.4100"},
         "yes_ask": {"close": 45, "close_dollars": "0.4500"},
         "price": {"close": None, "close_dollars": None, "mean": None},
         "volume": 12, "open_interest": 300},
        {"end_period_ts": 1754010000,                     # integer cents only
         "yes_bid": {"close": 40}, "yes_ask": {"close": 44},
         "price": {"close": 42}, "volume_fp": "3.00", "open_interest_fp": "301.00"},
    ]}
    dl = parse_candles(live, "KXFED-26OCT-T3.75")
    assert abs(dl.loc[0, "mid"] - 0.43) < 1e-12 and abs(dl.loc[1, "mid"] - 0.42) < 1e-12
    assert abs(dl.loc[1, "trade_close"] - 0.42) < 1e-12 and dl.loc[1, "volume"] == 3.0
    print("Self-test passed: market and candle parsing behave as expected.")
    print(df[["datetime", "bid_close", "ask_close", "mid", "spread",
              "trade_close", "volume", "two_sided"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="offline parsing test")
    ap.add_argument("--inventory-only", action="store_true",
                    help="list markets and counts, skip candles")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        run(a.inventory_only)
