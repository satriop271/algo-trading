"""
ORB with MA trend filter: compare all setups vs trend-aligned only.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import TRAILING_M30

MA_PERIOD = 50
cfg = {**TRAILING_M30}

def compute_trend_series(df, ma_period=MA_PERIOD):
    daily = df["close"].resample("D").last().dropna()
    ma    = daily.rolling(ma_period).mean()
    return np.sign(daily - ma).shift(1)

if __name__ == "__main__":
    df, spread = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))

    trend = compute_trend_series(df)
    cfg["trend_series"] = trend

    setups = build_setups(df, cfg).dropna(subset=["trend"]).reset_index(drop=True)
    aligned = setups[setups["side"] == setups["trend"]]
    print(f"\n{len(aligned)}/{len(setups)} setups aligned with MA{MA_PERIOD} trend")

    analyze(setups,  df, spread, label=f"All setups (no filter)", cfg=cfg)
    analyze(aligned, df, spread, label=f"Trend-aligned only (MA{MA_PERIOD})", cfg=cfg)
