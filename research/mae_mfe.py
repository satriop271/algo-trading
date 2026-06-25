"""
MAE/MFE distribution report for TRAILING_M30 and TRAILING_H1.

Answers: is BREAKEVEN_TRIGGER_R = 1.0 well-calibrated?
  - If most winners' MFE stays below 1R, the trigger never fires on them.
  - If most winners' MFE reaches 2R+, we may be exiting breakeven too early.

Usage:
    python research/mae_mfe.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orb.core import load_mt5_data, build_setups
from orb.configs import TRAILING_M30, TRAILING_H1

BREAKEVEN_R = 1.0
MFE_BUCKETS = [(0, 1), (1, 2), (2, 3), (3, 5), (5, None)]


def bucket_label(lo, hi):
    return f"<{hi}R" if lo == 0 else (f">{lo}R" if hi is None else f"{lo}–{hi}R")


def report(label, cfg):
    print(f"\n{'='*60}")
    print(f"  {label}  —  MAE / MFE Analysis")
    print(f"{'='*60}")

    df, _ = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))
    setups = build_setups(df, cfg)

    if setups.empty or "mfe_r" not in setups.columns:
        print("No setups or mfe_r column missing.")
        return

    # pnl proxy: side * (exit - entry) in R units
    setups["pnl_r"] = setups["side"] * (setups["exit_price"] - setups["entry"]) / setups["stop_dist"]
    winners = setups[setups["pnl_r"] > 0]
    losers  = setups[setups["pnl_r"] <= 0]

    # --- MFE for winners ---
    print(f"\nWinners: {len(winners)} of {len(setups)} trades ({len(winners)/len(setups)*100:.1f}%)")
    if len(winners):
        mfe = winners["mfe_r"]
        print(f"  Median MFE:  {mfe.median():.2f}R")
        print(f"  Mean MFE:    {mfe.mean():.2f}R")
        print(f"  Max MFE:     {mfe.max():.2f}R")
        print(f"\n  MFE distribution (winning trades):")
        for lo, hi in MFE_BUCKETS:
            mask = (mfe >= lo) & (mfe < hi if hi is not None else True)
            n = mask.sum()
            pct = n / len(winners) * 100
            bar = "#" * int(pct / 2)
            print(f"    {bucket_label(lo, hi):>8s}  {n:4d}  ({pct:5.1f}%)  {bar}")

        never_reached_be = (mfe < BREAKEVEN_R).sum()
        reached_2r       = (mfe >= 2.0).sum()
        print(f"\n  MFE never reached {BREAKEVEN_R}R (BE trigger dead on them): "
              f"{never_reached_be} ({never_reached_be/len(winners)*100:.1f}%)")
        print(f"  MFE reached ≥2R (1R trigger may be too tight):            "
              f"{reached_2r} ({reached_2r/len(winners)*100:.1f}%)")

    # --- MAE for losers ---
    print(f"\nLosers: {len(losers)}")
    if len(losers):
        mae = losers["mae_r"].abs()  # mae_r is negative; abs for readability
        print(f"  Median |MAE|: {mae.median():.2f}R  (losers went this far against before stopping)")
        print(f"  Mean |MAE|:   {mae.mean():.2f}R")
        stopped_at_r = (mae >= 0.95).sum()
        print(f"  Stopped at ~1R or beyond: {stopped_at_r} ({stopped_at_r/len(losers)*100:.1f}%)")


if __name__ == "__main__":
    report("TRAILING_M30", TRAILING_M30)
    report("TRAILING_H1",  TRAILING_H1)
