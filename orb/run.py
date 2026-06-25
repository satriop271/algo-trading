"""
Production entry point for live/paper trading on VPS.

Usage:
    python -m orb.run --config trailing_m30
    python -m orb.run --config trailing_h1
"""
import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from orb.core import load_mt5_data, build_setups, analyze, log_experiment
from orb.pivot import detect_stagnation, format_pivot_report
from orb.configs import CONFIGS

parser = argparse.ArgumentParser()
parser.add_argument("--config", default="trailing_m30", choices=list(CONFIGS),
                    help="Which strategy config to run")
parser.add_argument("--idea-type", default="param_variant",
                    choices=["new_idea", "param_variant", "feature_add"],
                    help="Journal entry type (default: param_variant)")
parser.add_argument("--notes", default="", help="Free-text notes for journal row")
parser.add_argument("--no-journal", action="store_true", help="Skip writing to journal.csv")
args = parser.parse_args()

cfg = CONFIGS[args.config]
print(f"Config: {args.config}  ({cfg['symbol']} {cfg['timeframe']})")

df, spread = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))
setups = build_setups(df, cfg)
result = analyze(setups, df, spread, label=args.config, cfg=cfg)
if result and not args.no_journal:
    log_experiment(result, idea_type=args.idea_type, notes=args.notes)
    print(f"Journal: logged to journal.csv")
    print(format_pivot_report(detect_stagnation()))
