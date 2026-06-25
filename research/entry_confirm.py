"""
ORB with entry confirmation: skip if the bar immediately after OR contradicts OR direction.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import TRAILING_M30, ENTRY_CONFIRM_M30

if __name__ == "__main__":
    df, spread = load_mt5_data(TRAILING_M30["symbol"], TRAILING_M30["timeframe"], TRAILING_M30.get("start_date"))

    setups_base    = build_setups(df, TRAILING_M30)
    setups_confirm = build_setups(df, ENTRY_CONFIRM_M30)

    analyze(setups_base,    df, spread, label="Baseline (trailing, no entry confirm)", cfg=TRAILING_M30)
    analyze(setups_confirm, df, spread, label="Entry confirmation filter",             cfg=ENTRY_CONFIRM_M30)
