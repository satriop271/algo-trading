"""
Run the 8-criterion edge scorecard against all four current configs.
Prints results to stdout and writes a permanent record to scorecard_YYYYMMDD.txt.

Usage:
    python research/scorecard_run.py
"""
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orb.core import load_mt5_data, build_setups
from orb.scorecard import score_strategy, format_scorecard
from orb.configs import TRAILING_M30, TRAILING_H1, TRAIL_PEAK_M30, TRAIL_PEAK_H1

RUNS = [
    ("trailing_m30  [CONTROL]",  TRAILING_M30),
    ("trailing_h1   [CONTROL]",  TRAILING_H1),
    ("trail_peak_m30 [EXP]",     TRAIL_PEAK_M30),
    ("trail_peak_h1  [EXP]",     TRAIL_PEAK_H1),
]

output_lines = [
    f"ORB Edge Strategy Scorecard",
    f"Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
    f"Configs: trailing_m30/h1 (control arms) vs trail_peak_m30/h1 (experiment arms)",
    "",
]

# Cache loaded data by (symbol, timeframe) to avoid duplicate MT5 fetches
_cache  = {}
results = []

for label, cfg in RUNS:
    key = (cfg["symbol"], cfg["timeframe"])
    if key not in _cache:
        print(f"\nLoading {cfg['symbol']} {cfg['timeframe']}...")
        _cache[key] = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))
    df, spread = _cache[key]

    print(f"\nBuilding setups: {label}")
    setups = build_setups(df, cfg)

    print(f"Scoring: {label}")
    result = score_strategy(setups, df, spread, cfg, label)
    results.append(result)

    block = format_scorecard(result)
    print("\n" + block)
    output_lines.append(block)
    output_lines.append("")

# ---------------------------------------------------------------------------
# Summary ranking table — answers "which is best" using OOS Sharpe / CAGR.
# The 8-criterion score answers "is this robust." These are different questions.
# ---------------------------------------------------------------------------
W = 66
header = (
    f"\n{'═' * W}\n"
    f"  RANKING  —  OOS performance (robustness score in brackets)\n"
    f"{'═' * W}\n"
    f"  {'Config':<28} {'OOS Sharpe':>10} {'OOS CAGR':>9} {'OOS MaxDD':>10} {'Score':>7} {'Verdict'}\n"
    f"{'─' * W}"
)

ranked = sorted(results, key=lambda r: r["oos_stats"].get("sharpe", float("-inf")), reverse=True)
rows = []
for r in ranked:
    oos  = r["oos_stats"]
    sh   = oos.get("sharpe",  float("nan"))
    cagr = oos.get("cagr",    float("nan"))
    dd   = oos.get("maxdd",   float("nan"))
    rows.append(
        f"  {r['label']:<28} {sh:>10.2f} {cagr*100:>8.1f}% {dd*100:>9.1f}% "
        f"[{r['overall_score']:>4.1f}] {r['final_verdict']}"
    )

footer = f"{'═' * W}"
ranking_block = header + "\n" + "\n".join(rows) + "\n" + footer

print(ranking_block)
output_lines.append(ranking_block)

# Write permanent record
out_path = f"scorecard_{datetime.utcnow().strftime('%Y%m%d')}.txt"
with open(out_path, "w", encoding="utf-8") as f:
    f.write("\n".join(output_lines))
print(f"\nRecord saved to {out_path}")
