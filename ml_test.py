"""
ml_test.py — Can a model using only the market's own past data beat the market price?
Plan fixed in advance: see claude/project-log-continued-2.md ("ML plan, fixed before running").
One row per contract in the main 30-day sample (start price 3-97c), at its path start.
Walk-forward by year of the result: test 2023, 2024, 2025, 2026, each trained on earlier years only.
Usage: python ml_test.py   (reads data/ and output/main30_contracts.csv)
"""
import sys, warnings; from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, str(Path(__file__).parent)); import build_panels as BP
warnings.filterwarnings("ignore")
rng = np.random.default_rng(20261218); B = 4000
OUT = Path("output")

# ---------------- 1. Inputs at each contract's start time
def build_features():
    C = pd.read_csv(OUT / "main30_contracts.csv"); C = C[C.p0.between(0.03, 0.97)].reset_index(drop=True)
    BP.DATA = Path("data"); m, c = BP.load()
    mm = m.set_index("ticker"); g = {t: d.sort_values("datetime") for t, d in c.groupby("ticker")}
    def last(t, when):
        d = g.get(t); 
        if d is None: return None
        d = d[d.datetime <= when]; return None if d.empty else d.iloc[-1]
    rows = []
    for _, r in C.iterrows():
        close = mm.close_time[r.ticker]; start = close - pd.Timedelta(days=int(r.days)); d = g[r.ticker]
        q = last(r.ticker, start)
        pr = lambda w: (lambda x: np.nan if x is None else x.price)(last(r.ticker, w))
        p1, p7 = pr(start - pd.Timedelta(days=1)), pr(start - pd.Timedelta(days=7))
        win = d[(d.datetime > start - pd.Timedelta(days=7)) & (d.datetime <= start)]
        vol = win.price.dropna().diff().std() if win.price.notna().sum() > 2 else 0.0
        # ladder position: strikes between this contract and the event's strike priced nearest 50c, at this moment
        ev = m[m.event_ticker == r.event].sort_values("k"); ks = ev.k.values
        ladder = np.array([np.nan if (x := last(t, start)) is None else x.price for t in ev.ticker])
        if np.isfinite(ladder).any():
            k50 = ks[np.nanargmin(np.abs(ladder - 0.5))]; step = np.median(np.diff(ks)) if len(ks) > 1 else 1.0
            pos = (mm.k[r.ticker] - k50) / step
        else: pos = 0.0
        two = q is not None and bool(q.two_sided)
        rows.append(dict(ticker=r.ticker, event=r.event, group=r.group, year=r.year, y=r.y, p0=r.p0,
            logit=np.log(r.p0 / (1 - r.p0)), fav=max(r.p0, 1 - r.p0),
            spread=q.spread if two else 0.10, one_sided=0 if two else 1,
            chg1=0.0 if np.isnan(p1) else r.p0 - p1, chg7=0.0 if np.isnan(p7) else r.p0 - p7,
            new1=int(np.isnan(p1)), new7=int(np.isnan(p7)), volat=0.0 if np.isnan(vol) else vol,
            logvol=np.log1p(win.volume.sum()), logoi=np.log1p(q.open_interest if q is not None and pd.notna(q.open_interest) else 0),
            days=r.days, nstrikes=len(ks), ladder_pos=pos, unemp=int(r.group == "unemp"),
            ask=q.ask_close if two else np.nan, bid=q.bid_close if two else np.nan,
            price_check=q.price if q is not None else np.nan))
    return pd.DataFrame(rows)

FEATS = ["logit", "fav", "spread", "one_sided", "chg1", "chg7", "new1", "new7", "volat", "logvol", "logoi",
         "days", "nstrikes", "ladder_pos"]
def models():
    return {"M1 recalibrated price": ("logit_only", LogisticRegression(penalty=None, max_iter=2000)),
            "M2 logistic regression": ("all", make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))),
            "M3 boosted trees": ("all", HistGradientBoostingClassifier(max_depth=2, max_iter=100, learning_rate=0.05,
                                  min_samples_leaf=20, l2_regularization=1.0, random_state=0))}

def walk_forward(D, feats, label):
    preds = []
    for yr in [2023, 2024, 2025, 2026]:
        tr, te = D[D.year < yr], D[D.year == yr]
        if te.empty: continue
        out = te[["ticker", "event", "group", "year", "y", "p0", "ask", "bid"]].copy(); out["M0 market price"] = te.p0
        for name, (kind, mdl) in models().items():
            X = ["logit"] if kind == "logit_only" else feats
            if tr.y.nunique() < 2: out[name] = te.p0; continue          # cannot fit: fall back to price
            mdl.fit(tr[X], tr.y); out[name] = mdl.predict_proba(te[X])[:, 1]
        out["setup"] = label; preds.append(out)
    return pd.concat(preds)

def boot(df, f):
    ev = df.event.unique(); g = {e: d for e, d in df.groupby("event")}; v = []
    for _ in range(B):
        d = pd.concat([g[e] for e in rng.choice(ev, len(ev))]); v.append(f(d))
    return np.quantile(v, [.025, .975])

fee = lambda c: 0.07 * c * (1 - c)
def trades(df, col):
    q = df[col]; a, b = df.ask, df.bid
    yes = (q - a - fee(a) > 0.02) & a.notna(); no = ((1 - q) - (1 - b) - fee(1 - b) > 0.02) & b.notna() & ~yes
    t = pd.concat([df[yes].assign(pnl=df.y[yes] - a[yes] - fee(a[yes])),
                   df[no].assign(pnl=(1 - df.y[no]) - (1 - b[no]) - fee(1 - b[no]))])
    return t

if __name__ == "__main__":
    D = build_features(); D.to_csv(OUT / "ml_features.csv", index=False)
    L = []; P = lambda *a: L.append(" ".join(str(x) for x in a))
    P(f"Rows: {len(D)} (Fed {sum(D.group=='fed')}, unemployment {sum(D.group=='unemp')}); "
      f"price check: start price matches the quote at the start time for {np.mean(np.isclose(D.p0, D.price_check, atol=0.006)):.0%}")
    P("Rows by year of result:", D.groupby(["group", "year"]).size().to_dict())
    pooled = walk_forward(D, FEATS + ["unemp"], "pooled")
    sep = pd.concat([walk_forward(D[D.group == gname], FEATS, "separate") for gname in ["fed", "unemp"]])
    allp = pd.concat([pooled, sep]); allp.to_csv(OUT / "ml_predictions.csv", index=False)
    cols = ["M0 market price", "M1 recalibrated price", "M2 logistic regression", "M3 boosted trees"]
    for setup, S0 in allp.groupby("setup"):
        P(f"\n===== {setup.upper()} MODELS — out-of-sample, test years 2023-2026")
        for gname, S in [("Fed", S0[S0.group == "fed"]), ("Unemployment", S0[S0.group == "unemp"]), ("Both", S0)]:
            P(f"\n{gname}: {len(S)} contracts, {S.event.nunique()} events")
            P(f"{'model':<26}{'Brier':>8}{'log loss':>10}{'Brier minus price [95%]':>30}")
            for col in cols:
                pr = S[col].clip(1e-4, 1 - 1e-4); br = ((pr - S.y) ** 2).mean()
                ll = -(S.y * np.log(pr) + (1 - S.y) * np.log(1 - pr)).mean()
                if col == cols[0]: P(f"{col:<26}{br:8.4f}{ll:10.4f}"); continue
                diff = lambda d, c=col: ((d[c] - d.y) ** 2).mean() - ((d[cols[0]] - d.y) ** 2).mean()
                lo, hi = boot(S, diff)
                P(f"{col:<26}{br:8.4f}{ll:10.4f}{diff(S):+12.4f} [{lo:+.4f}, {hi:+.4f}]")
            P("  Trading check (buy at quoted price, edge > 2c after fees, hold to result):")
            for col in cols[1:]:
                t = trades(S, col)
                if len(t) == 0: P(f"    {col:<24} no trades"); continue
                lo, hi = boot(t, lambda d: d.pnl.mean()) if t.event.nunique() > 1 else (np.nan, np.nan)
                P(f"    {col:<24} {len(t):>4} trades, mean profit {t.pnl.mean()*100:+.1f}c [{lo*100:+.1f}, {hi*100:+.1f}]")
    # which inputs carry weight: M2 fitted on all data (pooled)
    m2 = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(D[FEATS + ["unemp"]], D.y)
    coef = pd.Series(m2[-1].coef_[0], index=FEATS + ["unemp"]).sort_values(key=np.abs, ascending=False)
    P("\nM2 coefficients, all data, standardised inputs (size = weight):"); P(coef.round(3).to_string())
    txt = "\n".join(L); print(txt); (OUT / "ml_output.txt").write_text(txt + "\n")
