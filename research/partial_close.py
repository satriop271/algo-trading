"""
ORB with partial profit taking: close 50% at +1R, trail remainder to breakeven.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orb.core import load_mt5_data, build_setups, analyze, run_equity_curve, run_equity_curve_partial
from orb.configs import PARTIAL_M30, TRAILING_M30

PARTIAL_FRACTION = 0.5

if __name__ == "__main__":
    cfg = {**PARTIAL_M30}
    df, spread = load_mt5_data(cfg["symbol"], cfg["timeframe"], cfg.get("start_date"))
    setups = build_setups(df, cfg)

    analyze(setups, df, spread, label="Trailing stop, no partial close", cfg={**TRAILING_M30})

    def partial_eq(s, sc, aum0=cfg["aum_0"]):
        return run_equity_curve_partial(s, sc, PARTIAL_FRACTION, cfg["risk"], cfg["max_lev"], aum0)

    analyze(setups, df, spread,
            label=f"Partial close ({PARTIAL_FRACTION:.0%} at +1R, rest trails to breakeven)",
            cfg=cfg, equity_fn=partial_eq)
