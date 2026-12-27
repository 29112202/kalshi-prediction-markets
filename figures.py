"""figures.py — the five figures for the write-up (PNG 300 dpi + PDF).
Reads the saved outputs of main_30d.py, anchoring.py, news_reaction.py and re-runs one
setting of sim_fed_30d.py for the histogram. Usage: python figures.py"""
import re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in fm.findSystemFonts(): 
    if "lmroman" in f: fm.fontManager.addfont(f)
FED, UNE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "Latin Modern Roman", "mathtext.fontset": "cm", "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100})
def save(fig, name):
    fig.tight_layout(); fig.savefig(f"figures/{name}.png", dpi=300); fig.savefig(f"figures/{name}.pdf"); plt.close(fig)
ci = lambda s: [float(x) for x in re.findall(r"-?\d+\.\d+", s)]

# ---- Figure 1: movement scores with 95% intervals
R = pd.read_csv("output/main30_results.csv")
rows = [("Movement score", "AL"), ("Noise-corrected", "AL_noise_corrected"), ("Path-free (FLB check)", "path_free")]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
for j, (grp, col, lab) in enumerate([("fed", FED, "Fed funds"), ("unemp", UNE, "Unemployment")]):
    r = R[(R.group == grp) & R.period.str.contains("all")].iloc[0]
    for i, (name, c) in enumerate(rows):
        y = i + (0.15 if j == 0 else -0.15); lo, hi = ci(r[c + "_ci"])
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(r[c], y, "o", color=col, ms=7, mec="white", mew=1.5, label=lab if i == 0 else None)
ax.axvline(1, color=INK, lw=1, ls="--"); ax.text(1.01, -0.42, "efficient = 1", color=INK2, fontsize=9)
ax.set_yticks(range(3)); ax.set_yticklabels([n for n, _ in rows]); ax.set_ylim(2.5, -0.55); ax.grid(axis="y", visible=False)
ax.set_xlabel("Score (below 1 = prices move too little; above 1 = too much)")
ax.set_title("Movement scores, 30 days before the result, with 95% intervals", fontsize=11, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2); save(fig, "fig1_movement_scores")

# ---- Figure 2: price bands vs win rates
Bd = pd.read_csv("output/main30_bands.csv")
fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.3), sharey=True)
for ax, (grp, col, lab) in zip(axs, [("fed", FED, "Fed funds"), ("unemp", UNE, "Unemployment")]):
    d = Bd[Bd.group == grp]
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.scatter(d.avg_price, d.win_rate, s=12 + 2.2 * d.contracts, color=col, edgecolor="white", lw=1.2, zorder=3)
    for _, r in d.iterrows():
        off = {("fed", "<10c"): (7, 3), ("fed", "10-25c"): (9, -2), ("fed", "25-50c"): (9, -11),
               ("fed", "50-75c"): (-30, -3), ("fed", "75-90c"): (-30, 3), ("fed", ">90c"): (-36, -2),
               ("unemp", "<10c"): (-26, 8), ("unemp", "10-25c"): (12, -2), ("unemp", ">90c"): (-36, 2)}.get((grp, r.p0), (9, -11))
        ax.annotate(f"n={r.contracts}", (r.avg_price, r.win_rate), xytext=off, textcoords="offset points", fontsize=7.5, color=INK2)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.04, 1.06); ax.set_aspect("equal")
    ax.set_title(lab, fontsize=10.5, loc="left"); ax.set_xlabel("Average starting price")
axs[0].set_ylabel("Share that paid out")
axs[0].text(0.45, 0.03, "dashed line = fair pricing\ndot size = number of contracts", fontsize=8, color=INK2)
fig.suptitle("Starting price against outcome, by price band (30 days before)", fontsize=11, x=0.02, ha="left")
save(fig, "fig2_price_bands")

# ---- Figure 3: fair-market simulation for the Fed
src = open("sim_fed_30d.py").read(); exec(src[:src.index("L = [")])
rng2 = np.random.default_rng(7); sims = np.array([one(0.3, 4, rng2)[0] for _ in range(4000)])
fig, ax = plt.subplots(figsize=(6.2, 3.3))
ax.hist(sims, bins=50, color="#9dc8f7", edgecolor="white", lw=0.6)
ax.axvline(real_AL, color=FED, lw=2); ax.axvline(1, color=INK2, lw=1, ls="--")
ax.text(real_AL - 0.02, ax.get_ylim()[1] * 0.75, f"real Fed\nmarket\n{real_AL:.2f}", color=INK, fontsize=9, ha="right")
ax.text(1.02, ax.get_ylim()[1] * 0.97, "fair value 1", color=INK2, fontsize=9)
ax.set_xlabel("Movement score"); ax.set_ylabel("Simulated markets"); ax.grid(axis="x", visible=False)
ax.set_title(f"Movement scores of 4,000 simulated fair Fed markets with the same contracts\n{(sims <= real_AL).mean():.1%} score as low as the real market",
             fontsize=10.5, loc="left")
save(fig, "fig3_fair_market_simulation")

# ---- Figure 4: Kalshi vs futures misses
A = pd.read_csv("output/anchoring_events.csv").dropna(subset=["futures_miss"])
x, y = A.futures_miss * 100, A.kalshi_miss * 100
fig, ax = plt.subplots(figsize=(4.8, 4.2))
lim = [-15, 6]; ax.plot(lim, lim, color=INK2, lw=1, ls="--")
ax.scatter(x, y, s=40, color=FED, edgecolor="white", lw=1.2, zorder=3)
for ev, lab in [("FED-24SEP", "Sep 2024"), ("KXFED-26JUL", "Jul 2026"), ("FED-22JUN", "Jun 2022")]:
    r = A[A.event == ev].iloc[0]
    ax.annotate(lab, (r.futures_miss * 100, r.kalshi_miss * 100), xytext=(8, -3), textcoords="offset points", fontsize=8.5, color=INK)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
ax.set_xlabel("Futures market's miss (basis points)"); ax.set_ylabel("Kalshi's miss (basis points)")
ax.set_title(f"Misses at each Fed decision, {len(A)} meetings\n(dashed line = identical misses; correlation {np.corrcoef(x, y)[0,1]:.2f})", fontsize=10.5, loc="left")
save(fig, "fig4_kalshi_vs_futures")

# ---- Figure 5: jobs-report reaction
N = pd.read_csv("output/news_reaction_events.csv").dropna(subset=["surprise_pp", "reaction_pp"])
x, y = N.surprise_pp * 100, N.reaction_pp * 100
b, a = np.polyfit(x, y, 1)
fig, ax = plt.subplots(figsize=(6.2, 3.3))
ax.axhline(0, color=INK2, lw=0.8); ax.axvline(0, color=INK2, lw=0.8)
ax.scatter(x, y, s=34, color=FED, edgecolor="white", lw=1.2, zorder=3)
xs = np.linspace(x.min(), x.max(), 10); ax.plot(xs, a + b * xs, color=INK, lw=1.5)
ax.text(xs[-1], a + b * xs[-1] - 1, f"slope {b:.2f}", fontsize=9, color=INK, ha="right", va="top")
ax.set_xlabel("Unemployment surprise (actual − Kalshi's expectation, basis points)")
ax.set_ylabel("Change in expected\nFed rate, 6 hours (bp)")
ax.set_title(f"Fed market reaction to {len(N)} jobs reports", fontsize=11, loc="left")
save(fig, "fig5_jobs_reaction")
print("done", real_AL, (sims <= real_AL).mean(), b)

# ---- Figure 6: ML models against the market price (out of sample, pooled models)
Pm = pd.read_csv("output/ml_predictions.csv"); Pm = Pm[Pm.setup == "pooled"]
mods = [("M1 recalibrated price", "Recalibrated price"), ("M2 logistic regression", "Logistic regression"),
        ("M3 boosted trees", "Boosted trees")]
rngf = np.random.default_rng(3)
def bdiff(S, col):
    d = ((S[col] - S.y) ** 2) - ((S["M0 market price"] - S.y) ** 2); ev = S.event.values
    evs = np.unique(ev); sums = pd.Series(d.values).groupby(ev).agg(["sum", "count"])
    bs = []
    for _ in range(2000):
        k = rngf.choice(evs, len(evs)); s = sums.loc[k]; bs.append(s["sum"].sum() / s["count"].sum())
    return d.mean(), *np.quantile(bs, [.025, .975])
fig, ax = plt.subplots(figsize=(6.2, 3.5))
for j, (grp, col, lab) in enumerate([("fed", FED, "Fed funds"), ("unemp", UNE, "Unemployment")]):
    S = Pm[Pm.group == grp]
    for i, (mc, name) in enumerate(mods):
        mval, lo, hi = bdiff(S, mc); y = i + (0.15 if j == 0 else -0.15)
        ax.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
        ax.plot(mval, y, "o", color=col, ms=7, mec="white", mew=1.5, label=lab if i == 0 else None)
ax.axvline(0, color=INK, lw=1, ls="--"); ax.text(0.001, -0.45, "same accuracy as the price", color=INK2, fontsize=9)
ax.set_yticks(range(3)); ax.set_yticklabels([n for _, n in mods]); ax.set_ylim(2.5, -0.6); ax.grid(axis="y", visible=False)
ax.set_xlabel("Brier score minus the price's (left of 0 = model better)")
ax.set_title("Model accuracy against the market price,\nout of sample, 2023–2026", fontsize=10.5, loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2); save(fig, "fig6_ml_vs_price")
