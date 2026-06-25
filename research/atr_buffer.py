"""
ORB with ATR buffer on stop: widens stop by N% of prior-day ATR.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import TRAILING_M30

ATR_PERIOD     = 14
ATR_BUFFER_MULT = 0.05

def compute_daily_atr(df, period=ATR_PERIOD):
    daily = df.resample("D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    daily["prev_close"] = daily["close"].shift(1)
    daily["tr"] = np.maximum(
        daily["high"] - daily["low"],
        np.maximum(abs(daily["high"] - daily["prev_close"]), abs(daily["low"] - daily["prev_close"]))
    )
    return daily["tr"].rolling(period).mean().shift(1)

if __name__ == "__main__":
    cfg_base = {**TRAILING_M30}
    df, spread = load_mt5_data(cfg_base["symbol"], cfg_base["timeframe"], cfg_base.get("start_date"))

    atr = compute_daily_atr(df)

    cfg_buf = {**TRAILING_M30, "atr_series": atr, "atr_buffer_mult": ATR_BUFFER_MULT}

    setups_base = build_setups(df, cfg_base)
    analyze(setups_base, df, spread, label="Trailing stop, no ATR buffer", cfg=cfg_base)

    setups_buf = build_setups(df, cfg_buf)
    analyze(setups_buf, df, spread,
            label=f"Trailing stop + ATR buffer ({ATR_BUFFER_MULT:.0%} of daily ATR)", cfg=cfg_buf)
