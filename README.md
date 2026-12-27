# Are Kalshi's macro prediction markets efficient?

**Weak-form efficiency and the favourite–longshot bias in Kalshi's Fed funds rate and US unemployment markets, July 2021 – December 2026**

Sarth Kavdikar · independent research project

📄 **[Read the paper (PDF)](Kalshi_paper.pdf)**

Kalshi lists contracts that pay $1 if, for example, the Fed's target rate ends up above 4.25% or the unemployment rate comes in above 4.2%. Each price is the market's probability. This project asks whether those prices are weak-form efficient (nothing in their own past predicts them or can be traded for profit after costs) and whether any mispricing takes the form of a favourite–longshot bias. It compares the Fed market, which sits next to a deep fed funds futures market, with the unemployment market, which has no such anchor.

## Main findings

Thirty days before each result, using hourly bid and ask quotes for 43 Fed meetings and 63 unemployment releases:

| | Fed funds | Unemployment |
|:--|:--|:--|
| Movement score (1 = efficient) | **0.49** [0.30, 0.73] | 1.13 [0.94, 1.34] |
| Path-free score (below 1 = favourite–longshot bias) | 0.68 [0.40, 1.06] | 0.91 [0.79, 1.05] |
| Day-to-day reversal | 0.00 | −0.28 |
| Best strategy after fees and spreads | +4.7c, not significant | −2.9c |

- **Neither market can be beaten after costs.**
- **Fed prices move about half as much as a fair market's would.** A month out, favourites are priced slightly too low and then drift towards the outcome as the Fed signals its decision. A fair market scores this low in under 1% of simulations.
- **At each decision, Kalshi tracks the fed funds futures market** (correlation of the two markets' misses 0.91).
- **Fed prices react to jobs reports within hours**, in the right direction, with no later drift.
- **Machine-learning models using only past market data forecast no better than the price** (walk-forward, out of sample 2023–2026).
- **No clear favourite–longshot bias** in either market.

![Movement scores](figures/fig1_movement_scores.png)

## How to reproduce

```bash
pip install -r requirements.txt
python kalshi_ingest.py --inventory-only   # list contracts and check counts
python kalshi_ingest.py                    # download hourly quotes into data/ (about 1 hour)
# download USMPD.xlsx (see Data below) and save it as data/USMPD.xlsx
python run_all.py                          # rebuild every result and figure (15-20 min)
```

Results are written to `output/` and figures to `figures/`. The `results/` folder holds the outputs from the run reported above, so the numbers can be checked without re-running anything.

## Data

- **Kalshi** public API (no key needed): every settled contract in the `KXFED`/`FED` and `KXU3` series and its hourly candlesticks (best bid, best ask, last trade, volume, open interest). `kalshi_ingest.py` downloads everything; raw data is not committed to this repository.
- **San Francisco Fed, U.S. Monetary Policy Event-Study Database (USMPD)**, Acosta et al. (2025). Download `USMPD.xlsx` from the San Francisco Fed's website and place it in `data/`. Used for the futures-market surprise at each FOMC statement.

## What each script does

| Script | Purpose |
|:--|:--|
| `kalshi_ingest.py` | Downloads contracts and hourly quotes from Kalshi (live and historical endpoints) |
| `build_panels.py` | Shared loader: bid–ask midpoints, one-sided quote rule, event structure |
| `main_30d.py` | Main tests at 30 days: movement score (Augenblick–Lazarus), path-free score, reversal, price bands; event bootstrap |
| `profitability.py` | Trading strategies at quoted prices after Kalshi's fees |
| `news_reaction.py` | Reaction of the Fed market to each monthly jobs report |
| `anchoring.py` | Kalshi's miss vs the futures market's miss at each Fed decision |
| `sim_fed_30d.py` | Replays the real Fed contracts in simulated fair markets |
| `fed_explain.py` | Why the Fed market moves too little: favourite win rates and drift |
| `ml_test.py` | Logistic regression and gradient-boosted trees vs the market price, walk-forward |
| `figures.py` | All six figures |
| `run_all.py` | Runs the analysis steps in order |
| `efficiency_tests.py` | Robustness: other horizons (1, 7, 14, 45 days) and hourly / 6-hourly sampling |
| `calibration_wcb.py` | Robustness: logistic calibration regression with wild cluster bootstrap and simulation-based test |
| `power_simulation.py` | Power check run before the analysis; also provides estimators used by `build_panels.py` |

## Method notes

- Price = bid–ask midpoint. A lone ask of 3c or less, or a lone bid of 97c or more, is used at the extreme; other one-sided quotes give no price.
- Each path starts 30 days before the result, or at the first two-sided quote with a spread of at most 10c. Only contracts starting at 3–97c are tested.
- One number settles every strike in an event, so all uncertainty comes from resampling whole events.
- Kalshi taker fee: 0.07 × P × (1 − P) per contract.
- The machine-learning plan (inputs, models and settings) was fixed before any model was fitted.

## Limitations

Small samples (40 usable Fed meetings), thin early markets, hourly rather than tick data, fee history before September 2022 unconfirmed, and futures data only at the moment of each decision rather than daily.
