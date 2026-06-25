"""
Compare the same ORB strategy across M15, M30, H1 on USTEC.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orb.core import load_mt5_data, build_setups, analyze

# bars_per_hour * 8h session, 5h min rest, 20h lookout
TF_PARAMS = {
    "M15": dict(min_session_bars=32, min_rest_of_day=20, lookout_bars=80),
    "M30": dict(min_session_bars=16, min_rest_of_day=10, lookout_bars=40),
    "H1":  dict(min_session_bars=8,  min_rest_of_day=5,  lookout_bars=20),
}
BASE = dict(symbol="USTEC", start_date="2024-01-01", risk=0.01, max_lev=4, aum_0=25000,
            use_trailing_stop=True, breakeven_trigger_r=1.0)

if __name__ == "__main__":
    for tf, params in TF_PARAMS.items():
        cfg = {**BASE, "timeframe": tf, **params}
        df, spread = load_mt5_data(cfg["symbol"], tf, cfg.get("start_date"))
        setups = build_setups(df, cfg)
        analyze(setups, df, spread, label=f"USTEC {tf}", cfg=cfg)
