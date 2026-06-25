"""
Time-series momentum (TSMOM) on daily XAUUSD, EURUSD, USTEC.
Monthly signal lock, vol-scaled sizing.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from orb.core import load_mt5_data, summary_stats

SYMBOLS      = ["XAUUSD", "EURUSD", "USTEC"]
LOOKBACK     = 252
VOL_LOOKBACK = 60
TARGET_VOL   = 0.10
MAX_LEV      = 3.0
CASH         = 10000


def compute_tsmom(price_df, spread_cost_pct=0.0):
    dr       = price_df["close"].pct_change()
    signal   = np.sign(price_df["close"].pct_change(LOOKBACK))
    vol_sc   = (TARGET_VOL / (dr.rolling(VOL_LOOKBACK).std() * np.sqrt(252))).clip(upper=MAX_LEV)
    raw_w    = (signal * vol_sc).shift(1)
    month    = price_df.index.to_series().dt.to_period("M")
    is_new   = month.ne(month.shift(1))
    locked_w = raw_w.where(is_new).ffill().fillna(0)
    cost     = np.where(is_new & locked_w.ne(locked_w.shift(1)),
                        abs(locked_w - locked_w.shift(1).fillna(0)) * spread_cost_pct, 0)
    return locked_w.shift(1).fillna(0) * dr - cost, dr


def _print(returns, name):
    eq = CASH * (1 + returns.fillna(0)).cumprod()
    s  = summary_stats(pd.DataFrame({"aum": eq}), CASH)
    print(f"{name:32s}  CAGR={s['cagr']*100:7.2f}%  Sharpe={s['sharpe']:6.3f}  "
          f"MaxDD={s['maxdd']*100:7.2f}%  Final=${eq.iloc[-1]:,.2f}")


if __name__ == "__main__":
    price_data, spread_costs = {}, {}
    for sym in SYMBOLS:
        df, spread = load_mt5_data(sym, "D1")
        price_data[sym]  = df[["close"]]
        # spread as fraction of price
        spread_costs[sym] = spread / df["close"].iloc[-1]

    common_start = max(df.index.min() for df in price_data.values())
    for sym in price_data:
        price_data[sym] = price_data[sym][price_data[sym].index >= common_start]
    print(f"\nCommon start: {common_start}\n")

    strat_rets, bh_rets = {}, {}
    for sym in SYMBOLS:
        sr, dr = compute_tsmom(price_data[sym], spread_costs[sym])
        strat_rets[sym] = sr
        bh_rets[sym]    = dr
        _print(sr, f"{sym} (TSMOM)")
        _print(dr, f"{sym} (buy & hold)")

    print("-" * 80)
    _print(pd.DataFrame(strat_rets).mean(axis=1), "PORTFOLIO (TSMOM, equal-wt)")
    _print(pd.DataFrame(bh_rets).mean(axis=1),    "PORTFOLIO (buy & hold, equal-wt)")

    print("\n=== Year-by-year (portfolio TSMOM vs B&H) ===")
    combined     = pd.DataFrame(strat_rets).mean(axis=1).fillna(0)
    combined_bh  = pd.DataFrame(bh_rets).mean(axis=1).fillna(0)
    yearly_s  = (1 + combined).groupby(combined.index.year).prod() - 1
    yearly_bh = (1 + combined_bh).groupby(combined_bh.index.year).prod() - 1
    print(f"{'Year':>6}  {'TSMOM':>9}  {'BuyHold':>9}")
    for yr in yearly_s.index:
        print(f"{yr:>6d}  {yearly_s[yr]*100:8.2f}%  {yearly_bh.get(yr, float('nan'))*100:8.2f}%")
