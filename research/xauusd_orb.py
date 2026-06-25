"""
ORB on XAUUSD M30 — same trailing-stop logic as the USTEC production config.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import XAUUSD_M30

if __name__ == "__main__":
    cfg = XAUUSD_M30
    df, spread = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))

    setups_base     = build_setups(df, {**cfg, "use_trailing_stop": False})
    setups_trailing = build_setups(df, cfg)

    analyze(setups_base,     df, spread, label="XAUUSD M30 Baseline",       cfg=cfg)
    analyze(setups_trailing, df, spread, label="XAUUSD M30 Trailing stop",  cfg=cfg)
