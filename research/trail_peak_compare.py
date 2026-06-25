"""
Compare breakeven-lock vs 1R-trailing-peak for both M30 and H1.
Runs all four configs through the full pipeline: walk-forward, random baseline, concentration.

Usage:
    python research/trail_peak_compare.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import TRAILING_M30, TRAIL_PEAK_M30, TRAILING_H1, TRAIL_PEAK_H1


def compare(baseline_cfg, peak_cfg, baseline_label, peak_label):
    df, spread = load_mt5_data(
        baseline_cfg["symbol"], baseline_cfg["timeframe"], baseline_cfg.get("start_date")
    )
    setups_base = build_setups(df, baseline_cfg)
    setups_peak = build_setups(df, peak_cfg)

    print("\n" + "=" * 70)
    print(f"  BASELINE — {baseline_label}")
    print("=" * 70)
    analyze(setups_base, df, spread, label=baseline_label, cfg=baseline_cfg)

    print("\n" + "=" * 70)
    print(f"  VARIANT  — {peak_label}")
    print("=" * 70)
    analyze(setups_peak, df, spread, label=peak_label, cfg=peak_cfg)


compare(TRAILING_M30, TRAIL_PEAK_M30,
        "trailing_m30 (breakeven lock at +1R)",
        "trail_peak_m30 (1R trailing peak)")

compare(TRAILING_H1, TRAIL_PEAK_H1,
        "trailing_h1 (breakeven lock at +1R)",
        "trail_peak_h1 (1R trailing peak)")
