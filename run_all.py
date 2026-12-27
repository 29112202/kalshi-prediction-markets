"""
run_all.py — rebuild every result and figure from the raw data, in order.

Before running:
  1. python kalshi_ingest.py            (downloads Kalshi data into data/)
  2. Put the San Francisco Fed's USMPD.xlsx in data/ (see README)
Then:
  python run_all.py                     (about 15-20 minutes on a laptop)
  python run_all.py --skip-sim          (skips the slow fair-market simulation)
"""
import subprocess, sys, time
from pathlib import Path

STEPS = [
    ("Main 30-day tests (movement, reversal, price bands)", ["main_30d.py", "data"]),
    ("Profit after costs",                                   ["profitability.py", "data"]),
    ("Jobs-report reaction",                                 ["news_reaction.py", "data"]),
    ("Kalshi vs fed funds futures",                          ["anchoring.py", "data", "data/USMPD.xlsx"]),
    ("Fair-market simulation (slow)",                        ["sim_fed_30d.py"]),
    ("Why the Fed market moves too little",                  ["fed_explain.py"]),
    ("Machine-learning test",                                ["ml_test.py"]),
    ("Figures",                                              ["figures.py"]),
]

SAVE_STDOUT = {"main_30d.py": "main30_output.txt", "profitability.py": "profitability_output.txt",
               "news_reaction.py": "news_reaction_output.txt"}

if __name__ == "__main__":
    here = Path(__file__).parent
    if not (here / "data" / "candles.csv").exists():
        sys.exit("data/candles.csv not found: run  python kalshi_ingest.py  first (see README).")
    if not (here / "data" / "USMPD.xlsx").exists():
        sys.exit("data/USMPD.xlsx not found: download it from the San Francisco Fed (see README).")
    (here / "output").mkdir(exist_ok=True); (here / "figures").mkdir(exist_ok=True)
    for name, cmd in STEPS:
        if "--skip-sim" in sys.argv and cmd[0] == "sim_fed_30d.py":
            print(f"-- skipping: {name}"); continue
        print(f"\n== {name}: python {' '.join(cmd)}"); t = time.time()
        r = subprocess.run([sys.executable] + cmd, cwd=here, capture_output=True, text=True)
        print(r.stdout[-3000:])
        if r.returncode != 0:
            print(r.stderr); sys.exit(f"Step failed: {name}")
        if cmd[0] in SAVE_STDOUT:                      # these scripts print their results
            (here / "output" / SAVE_STDOUT[cmd[0]]).write_text(r.stdout)
        print(f"   done in {time.time() - t:.0f}s")
    print("\nAll done. Results are in output/, figures in figures/.")
