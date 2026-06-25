"""
Replay historical bars through the live monitor's process_bar() logic.

Pulls N bars of real OHLCV data from MT5 (same API the backtest uses),
feeds them one at a time through each of the four arms, and prints the
same log lines the live monitor would have printed — without touching
live state files or placing orders.

Usage:
    python tools/replay_monitor.py             # last 48 M30 bars (~1 day)
    python tools/replay_monitor.py --bars 96   # last 96 M30 bars (~2 days)
    python tools/replay_monitor.py --arm CTRL-M30   # single arm only
"""
import argparse
import os
import sys
from datetime import datetime

import MetaTrader5 as mt5
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# live_monitor parses sys.argv at module level; clear it before importing
_argv, sys.argv = sys.argv, sys.argv[:1]
from orb.live_monitor import STRATEGIES, process_bar, SYMBOL
sys.argv = _argv

REPLAY_AUM = 25_000   # fixed equity for sizing — not queried from MT5

# Patch mt5.account_info() so process_bar() sizing works when MT5 isn't connected
class _FakeAccount:
    equity = REPLAY_AUM

_orig_account_info = mt5.account_info
mt5.account_info = lambda: _orig_account_info() or _FakeAccount()

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--bars", type=int, default=48,
                    help="Number of M30 bars to replay (default 48 = ~1 day)")
parser.add_argument("--arm", default=None, choices=list(STRATEGIES),
                    help="Replay a single arm only (default: all four)")
args = parser.parse_args()

arms = {args.arm: STRATEGIES[args.arm]} if args.arm else STRATEGIES

# ---------------------------------------------------------------------------
# MT5 setup
# ---------------------------------------------------------------------------
if not mt5.initialize():
    print(f"MT5 init failed: {mt5.last_error()}")
    sys.exit(1)

if not mt5.symbol_select(SYMBOL, True):
    print(f"Symbol select failed: {mt5.last_error()}")
    mt5.shutdown()
    sys.exit(1)

TF_BARS = {
    mt5.TIMEFRAME_M30: args.bars,
    mt5.TIMEFRAME_H1:  max(1, args.bars // 2),
}

# ---------------------------------------------------------------------------
# Fetch bars per timeframe (fetch once, share across arms on same timeframe)
# ---------------------------------------------------------------------------
bar_cache = {}
for tf in set(cfg["timeframe"] for cfg in arms.values()):
    n     = TF_BARS[tf]
    rates = mt5.copy_rates_from_pos(SYMBOL, tf, 0, n)
    if rates is None or len(rates) == 0:
        print(f"No bars returned for timeframe {tf}")
        mt5.shutdown()
        sys.exit(1)
    bar_cache[tf] = list(rates)
    label = "M30" if tf == mt5.TIMEFRAME_M30 else "H1"
    print(f"Fetched {len(rates)} {label} bars: "
          f"{datetime.utcfromtimestamp(int(rates[0]['time'])).strftime('%Y-%m-%d %H:%M')} "
          f"-> {datetime.utcfromtimestamp(int(rates[-1]['time'])).strftime('%Y-%m-%d %H:%M')} UTC")

mt5.shutdown()

# ---------------------------------------------------------------------------
# Replay — fresh in-memory state per arm, no state files touched
# ---------------------------------------------------------------------------
SEP = "=" * 66

print(f"\n{SEP}")
print(f"  REPLAY: {args.bars} M30 bars ({max(1, args.bars//2)} H1 bars)  equity=${REPLAY_AUM:,}")
print(f"  Arms: {', '.join(arms)}")
print(SEP + "\n")

for tag, cfg in arms.items():
    state = {
        "last_processed_bar": None,
        "open_position":      None,
        "or_open":            None,
        "or_close":           None,
        "or_high":            None,
        "or_low":             None,
        "or_recorded_date":   None,
        "waiting_for_entry":  False,
        "virtual_aum":        25000.0,
    }

    bars = bar_cache[cfg["timeframe"]]
    print(f"{SEP}")
    print(f"  ARM: {tag}  ({cfg['role']})  trail_peak={cfg['trail_peak']}")
    print(SEP)

    for bar in bars:
        state = process_bar(
            tag, bar, state,
            cfg["session_open_hour"], cfg["end_of_session_hour"],
            cfg["breakeven_trigger_r"], cfg["trail_peak"], cfg["trail_r"],
        )

    if state["open_position"] is not None:
        pos = state["open_position"]
        print(f"  [END OF REPLAY] {tag}: position still open at "
              f"entry={pos['entry']:.2f} stop={pos['current_stop']:.2f} "
              f"side={'LONG' if pos['side']==1 else 'SHORT'}")
    else:
        print(f"  [END OF REPLAY] {tag}: no open position")
    print()
