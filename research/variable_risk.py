"""
ORB with variable position sizing: full risk on trend-aligned, half on counter-trend.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from orb.core import load_mt5_data, build_setups, analyze, run_equity_curve, run_equity_curve_variable_risk
from orb.configs import TRAILING_M30

MA_PERIOD    = 50
RISK_ALIGNED = 0.01
RISK_COUNTER = 0.005
cfg = {**TRAILING_M30}

def compute_trend_series(df, ma_period=MA_PERIOD):
    import pandas as pd
    daily = df["close"].resample("D").last().dropna()
    return (daily - daily.rolling(ma_period).mean()).apply(lambda x: 1 if x > 0 else (-1 if x < 0 else 0)).shift(1)

if __name__ == "__main__":
    df, spread = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))
    cfg["trend_series"] = compute_trend_series(df)

    setups = build_setups(df, cfg).dropna(subset=["trend"]).reset_index(drop=True)

    n_aligned = (setups["side"] == setups["trend"]).sum()
    print(f"\n{n_aligned}/{len(setups)} setups aligned with MA{MA_PERIOD} trend")

    # baseline: uniform 1% risk
    analyze(setups, df, spread, label="Baseline (uniform 1% risk)", cfg=cfg)

    # variable risk equity curve
    vr_curve, vr_trades = run_equity_curve_variable_risk(
        setups, spread, risk_aligned=RISK_ALIGNED, risk_counter=RISK_COUNTER,
        max_lev=cfg["max_lev"], aum0=cfg["aum_0"]
    )
    aligned_pnl  = vr_trades[vr_trades["aligned"]]["pnl"].sum()
    counter_pnl  = vr_trades[~vr_trades["aligned"]]["pnl"].sum()

    def var_eq(s, sc, aum0=cfg["aum_0"]):
        return run_equity_curve_variable_risk(s, sc, RISK_ALIGNED, RISK_COUNTER, cfg["max_lev"], aum0)

    analyze(setups, df, spread,
            label=f"Variable risk (aligned={RISK_ALIGNED:.1%}, counter={RISK_COUNTER:.1%})",
            cfg=cfg, equity_fn=var_eq)
    print(f"  Trend-aligned PnL: ${aligned_pnl:,.2f}  |  Counter-trend PnL: ${counter_pnl:,.2f}")
