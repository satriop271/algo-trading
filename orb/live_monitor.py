"""
Five-arm ORB live monitor (M30, USTEC):

  BODYSTEP-VOLFILT-M30        — trail_step_body + vol<1.5x  (99/yr, Sharpe 3.89)
  CLOSEBREAK-W1-M30           — close-breakout, no vol filter (73/yr, Sharpe 5.31) [reference vs VOLFILT]
  CLOSEBREAK-VOLFILT-M30      — close-breakout + vol<2.0x + min_or_range=40  (49/yr, Sharpe 6.45) [primary]
  CLOSEBREAK-VOLFILT-V2-M30   — same as VOLFILT + 2× risk when brk_dist<20% OR range  (reference vs V3)
  CLOSEBREAK-VOLFILT-V3-M30   — V2 + second boost trigger: vol>1.3× 20d median  (primary+sizing)
  CLOSEBREAK-VOLFILT-V4A-M30  — V3 + third boost trigger: 20d realized vol < 2.77% ann  (primary+sizing)

Arms removed after full-history validation confirmed they were superseded:
  CTRL, TRAILPEAK, TIGHTRAIL, STEPTRAIL, BODYSTEP (unfiltered), W2, W3

Usage:
    python -m orb.live_monitor                  # DRY_RUN=True (default, safe)
    python -m orb.live_monitor --dry-run false  # real orders — only when ready
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime

import MetaTrader5 as mt5
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orb.configs import (TRAILING_M30, CLOSE_BREAKOUT_M30,
                         BODYSTEP_VOLFILT_M30, CLOSEBREAK_VOLFILT_M30)

parser = argparse.ArgumentParser()
parser.add_argument("--dry-run", default="true", choices=["true", "false"])
args = parser.parse_args()
DRY_RUN = args.dry_run.lower() != "false"

SYMBOL       = TRAILING_M30["symbol"]
RISK         = TRAILING_M30["risk"]          # 1% base risk
MAX_LEV      = TRAILING_M30["max_lev"]
MIN_STOP_PCT = 0.0015
POLL_SECONDS = 60
LOG_FILE     = "orb_live_log.txt"
TRADE_LOG    = "trade_log.csv"

TF_M30 = mt5.TIMEFRAME_M30

STRATEGIES = {
    "BODYSTEP-VOLFILT-M30": {
        "timeframe":            TF_M30,
        "session_open_hour":    BODYSTEP_VOLFILT_M30["session_open_hour"],
        "end_of_session_hour":  BODYSTEP_VOLFILT_M30["end_of_session_hour"],
        "breakeven_trigger_r":  BODYSTEP_VOLFILT_M30["breakeven_trigger_r"],
        "trail_peak":           True,
        "trail_r":              BODYSTEP_VOLFILT_M30["trail_r"],
        "trail_r_tight":        BODYSTEP_VOLFILT_M30["trail_r_tight"],
        "trail_switch_r":       BODYSTEP_VOLFILT_M30["trail_switch_r"],
        "min_or_body_ratio":    BODYSTEP_VOLFILT_M30["min_or_body_ratio"],
        "vol_filter_threshold": BODYSTEP_VOLFILT_M30["vol_filter_threshold"],
        "vol_filter_window":    BODYSTEP_VOLFILT_M30["vol_filter_window"],
        "state_file":           "orb_state_bodystep_volfilt_m30.json",
        "close_breakout":       False,
    },
    "CLOSEBREAK-W1-M30": {
        "timeframe":                 TF_M30,
        "session_open_hour":         CLOSE_BREAKOUT_M30["session_open_hour"],
        "end_of_session_hour":       CLOSE_BREAKOUT_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSE_BREAKOUT_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSE_BREAKOUT_M30["trail_r"],
        "trail_r_tight":             CLOSE_BREAKOUT_M30["trail_r_tight"],
        "trail_switch_r":            CLOSE_BREAKOUT_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSE_BREAKOUT_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSE_BREAKOUT_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSE_BREAKOUT_M30["breakout_window"],
        "state_file":                "orb_state_closebreak_w1_m30.json",
        "close_breakout":            True,
    },
    "CLOSEBREAK-VOLFILT-M30": {
        "timeframe":                 TF_M30,
        "session_open_hour":         CLOSEBREAK_VOLFILT_M30["session_open_hour"],
        "end_of_session_hour":       CLOSEBREAK_VOLFILT_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSEBREAK_VOLFILT_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSEBREAK_VOLFILT_M30["trail_r"],
        "trail_r_tight":             CLOSEBREAK_VOLFILT_M30["trail_r_tight"],
        "trail_switch_r":            CLOSEBREAK_VOLFILT_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSEBREAK_VOLFILT_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSEBREAK_VOLFILT_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSEBREAK_VOLFILT_M30["breakout_window"],
        "vol_filter_threshold":      CLOSEBREAK_VOLFILT_M30["vol_filter_threshold"],
        "vol_filter_window":         CLOSEBREAK_VOLFILT_M30["vol_filter_window"],
        "min_or_range":              CLOSEBREAK_VOLFILT_M30.get("min_or_range"),
        "state_file":                "orb_state_closebreak_volfilt_m30.json",
        "close_breakout":            True,
    },
    # V2: identical to VOLFILT but boosts position to 2× risk when the breakout
    # bar closes barely past OR (<20% of OR range) — validated Z=3.07, beat 99.9% random
    "CLOSEBREAK-VOLFILT-V2-M30": {
        "timeframe":                 TF_M30,
        "session_open_hour":         CLOSEBREAK_VOLFILT_M30["session_open_hour"],
        "end_of_session_hour":       CLOSEBREAK_VOLFILT_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSEBREAK_VOLFILT_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSEBREAK_VOLFILT_M30["trail_r"],
        "trail_r_tight":             CLOSEBREAK_VOLFILT_M30["trail_r_tight"],
        "trail_switch_r":            CLOSEBREAK_VOLFILT_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSEBREAK_VOLFILT_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSEBREAK_VOLFILT_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSEBREAK_VOLFILT_M30["breakout_window"],
        "vol_filter_threshold":      CLOSEBREAK_VOLFILT_M30["vol_filter_threshold"],
        "vol_filter_window":         CLOSEBREAK_VOLFILT_M30["vol_filter_window"],
        "min_or_range":              CLOSEBREAK_VOLFILT_M30.get("min_or_range"),
        "boost_dist_threshold":      0.20,   # barely-through breakout threshold
        "boost_risk_multiplier":     2.0,    # 2× risk when dist < threshold
        "state_file":                "orb_state_closebreak_volfilt_v2_m30.json",
        "close_breakout":            True,
    },
    # V3: V2 + second independent 2× trigger: OR bar vol > 1.3× 20d median
    # Logic: 2× risk if (dist<20%) OR (vol_ratio>1.3×), else 1%
    # Validated: perm Z=3.31 beat 100%, vol adds over V2 at 96.4% Z=1.83, OOS avg +0.936R
    "CLOSEBREAK-VOLFILT-V3-M30": {
        "timeframe":                 TF_M30,
        "session_open_hour":         CLOSEBREAK_VOLFILT_M30["session_open_hour"],
        "end_of_session_hour":       CLOSEBREAK_VOLFILT_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSEBREAK_VOLFILT_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSEBREAK_VOLFILT_M30["trail_r"],
        "trail_r_tight":             CLOSEBREAK_VOLFILT_M30["trail_r_tight"],
        "trail_switch_r":            CLOSEBREAK_VOLFILT_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSEBREAK_VOLFILT_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSEBREAK_VOLFILT_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSEBREAK_VOLFILT_M30["breakout_window"],
        "vol_filter_threshold":      CLOSEBREAK_VOLFILT_M30["vol_filter_threshold"],
        "vol_filter_window":         CLOSEBREAK_VOLFILT_M30["vol_filter_window"],
        "min_or_range":              CLOSEBREAK_VOLFILT_M30.get("min_or_range"),
        "boost_dist_threshold":      0.20,   # dist<20% triggers 2×
        "boost_vol_threshold":       1.30,   # vol>1.3× also triggers 2×
        "boost_risk_multiplier":     2.0,
        "state_file":                "orb_state_closebreak_volfilt_v3_m30.json",
        "close_breakout":            True,
    },
    # V4a: V3 + third independent 2× trigger: 20d annualized realized vol of OR bar returns < 2.77%
    # Logic: 2× risk if (dist<20%) OR (vol_ratio>1.3×) OR (rvol<2.77%), else 1%
    # Validated: standalone 100% Z=3.92, V3+ext 95.7% Z=1.73, OOS 3/3 folds, MC 100%
    "CLOSEBREAK-VOLFILT-V4A-M30": {
        "timeframe":                 TF_M30,
        "session_open_hour":         CLOSEBREAK_VOLFILT_M30["session_open_hour"],
        "end_of_session_hour":       CLOSEBREAK_VOLFILT_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSEBREAK_VOLFILT_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSEBREAK_VOLFILT_M30["trail_r"],
        "trail_r_tight":             CLOSEBREAK_VOLFILT_M30["trail_r_tight"],
        "trail_switch_r":            CLOSEBREAK_VOLFILT_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSEBREAK_VOLFILT_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSEBREAK_VOLFILT_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSEBREAK_VOLFILT_M30["breakout_window"],
        "vol_filter_threshold":      CLOSEBREAK_VOLFILT_M30["vol_filter_threshold"],
        "vol_filter_window":         CLOSEBREAK_VOLFILT_M30["vol_filter_window"],
        "min_or_range":              CLOSEBREAK_VOLFILT_M30.get("min_or_range"),
        "boost_dist_threshold":      0.20,   # dist<20% triggers 2×
        "boost_vol_threshold":       1.30,   # vol>1.3× also triggers 2×
        "boost_rvol_threshold":      2.77,   # rvol<2.77% ann also triggers 2× (Q1 of 3.5yr data)
        "boost_rvol_window":         20,     # rolling window for realized vol computation
        "boost_risk_multiplier":     2.0,
        "state_file":                "orb_state_closebreak_volfilt_v4a_m30.json",
        "close_breakout":            True,
    },
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_TRADE_LOG_HEADER = [
    "timestamp", "arm", "date", "side", "entry", "exit", "stop",
    "size", "stop_dist", "pnl_per_unit", "r_multiple",
    "dollar_pnl", "virtual_aum", "breakeven_triggered", "reason",
    "mae_r", "mfe_r", "entry_bar_time",
    "or_open", "or_close", "or_high", "or_low", "or_range",
    "closebreak_dist", "risk_used",
]

def log(tag, msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] [{tag}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def log_trade(tag, bar_time, pos, exit_price, reason, dollar_pnl, virtual_aum):
    write_header = not os.path.exists(TRADE_LOG)
    sd           = pos["initial_stop_dist"]
    pnl_per_unit = pos["side"] * (exit_price - pos["entry"])
    r_multiple   = pnl_per_unit / sd if sd else 0
    row = {
        "timestamp":           datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S"),
        "arm":                 tag,
        "date":                bar_time.date().isoformat(),
        "side":                "LONG" if pos["side"] == 1 else "SHORT",
        "entry":               round(pos["entry"], 2),
        "exit":                round(exit_price, 2),
        "stop":                round(pos["current_stop"], 2),
        "size":                pos["size"],
        "stop_dist":           round(sd, 2),
        "pnl_per_unit":        round(pnl_per_unit, 2),
        "r_multiple":          round(r_multiple, 3),
        "dollar_pnl":          round(dollar_pnl, 2),
        "virtual_aum":         round(virtual_aum, 2),
        "breakeven_triggered": pos["breakeven_triggered"],
        "reason":              reason,
        "mae_r":               round(pos["mae_r"], 3),
        "mfe_r":               round(pos["mfe_r"], 3),
        "entry_bar_time":      pos["entry_bar_time"],
        "or_open":             pos["or_open"],
        "or_close":            pos["or_close"],
        "or_high":             pos["or_high"],
        "or_low":              pos["or_low"],
        "or_range":            round(pos["or_high"] - pos["or_low"], 2),
        "closebreak_dist":     round(pos.get("closebreak_dist", -1), 4),
        "risk_used":           pos.get("risk_used", RISK),
    }
    with open(TRADE_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_TRADE_LOG_HEADER)
        if write_header:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

def load_state(state_file):
    if os.path.exists(state_file):
        with open(state_file) as f:
            return json.load(f)
    return {
        "last_processed_bar": None, "open_position": None,
        "or_open": None, "or_close": None, "or_high": None, "or_low": None,
        "or_recorded_date": None, "waiting_for_entry": False,
        "virtual_aum": 25000.0, "or_vol_history": [],
    }


def load_state_closebreak(state_file):
    if os.path.exists(state_file):
        with open(state_file) as f:
            return json.load(f)
    return {
        "last_processed_bar": None, "open_position": None,
        "or_open": None, "or_close": None, "or_high": None, "or_low": None,
        "or_recorded_date": None,
        "waiting_for_breakout": False,
        "bars_watched": 0,
        "waiting_for_closebreak_entry": False,
        "closebreak_side": None,
        "closebreak_dist": None,   # distance breakout bar closed past OR, as fraction of OR range
        "or_vol_ratio": None,      # OR bar vol / 20d median vol, for V3 boost
        "or_rvol": None,           # 20d annualized realized vol of OR bar returns, for V4a boost
        "virtual_aum": 25000.0, "or_vol_history": [], "or_rvol_history": [],
    }


def save_state(state_file, state):
    with open(state_file, "w") as f:
        json.dump(state, f, default=str)


def get_latest_closed_bar(symbol, timeframe):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 1, 1)
    if rates is None or len(rates) == 0:
        return None
    return rates[0]


# ---------------------------------------------------------------------------
# Trail-based bar processor (BODYSTEP-VOLFILT)
# ---------------------------------------------------------------------------

def process_bar(tag, bar, state, session_open_hour, end_of_session_hour,
                breakeven_trigger_r, trail_peak, trail_r,
                trail_r_tight=None, trail_switch_r=2.0,
                min_or_body_ratio=None, vol_filter_threshold=None, vol_filter_window=20):
    bar_time = datetime.utcfromtimestamp(int(bar["time"]))
    bar_key  = bar_time.isoformat()
    if state["last_processed_bar"] == bar_key:
        return state
    state["last_processed_bar"] = bar_key
    hour      = bar_time.hour
    today_str = bar_time.date().isoformat()

    if state["open_position"] is not None:
        pos               = state["open_position"]
        side              = pos["side"]
        current_stop      = pos["current_stop"]
        initial_stop_dist = pos["initial_stop_dist"]
        entry             = pos["entry"]

        if side == 1:
            pos["mae_r"] = max(pos["mae_r"], (entry - bar["low"])  / initial_stop_dist)
            pos["mfe_r"] = max(pos["mfe_r"], (bar["high"] - entry) / initial_stop_dist)
        else:
            pos["mae_r"] = max(pos["mae_r"], (bar["high"] - entry) / initial_stop_dist)
            pos["mfe_r"] = max(pos["mfe_r"], (entry - bar["low"])  / initial_stop_dist)

        hit_stop       = (side == 1 and bar["low"] <= current_stop) or \
                         (side == -1 and bar["high"] >= current_stop)
        is_session_end = hour >= end_of_session_hour

        if hit_stop or is_session_end:
            exit_price   = current_stop if hit_stop else bar["close"]
            pnl_per_unit = side * (exit_price - entry)
            dollar_pnl   = pnl_per_unit * pos["size"]
            state["virtual_aum"] += dollar_pnl
            reason = "stop hit" if hit_stop else "session end"
            log(tag, f"EXIT: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} exit={exit_price:.2f} "
                f"reason={reason} pnl_per_unit={pnl_per_unit:.2f} size={pos['size']} "
                f"virtual_aum=${state['virtual_aum']:,.2f}")
            log_trade(tag, bar_time, pos, exit_price, reason, dollar_pnl, state["virtual_aum"])
            if not DRY_RUN:
                log(tag, "  -> LIVE ORDER NOT YET IMPLEMENTED")
            state["open_position"] = None
        else:
            if not pos["breakeven_triggered"]:
                if ((side == 1 and bar["high"] >= entry + breakeven_trigger_r * initial_stop_dist) or
                        (side == -1 and bar["low"] <= entry - breakeven_trigger_r * initial_stop_dist)):
                    pos["breakeven_triggered"] = True
                    pos["peak_price"] = bar["high"] if side == 1 else bar["low"]
                    log(tag, f"Trail trigger: peak_price={pos['peak_price']:.2f}")

            if pos["breakeven_triggered"] and trail_peak:
                profit_r    = side * (pos["peak_price"] - entry) / initial_stop_dist
                eff_trail_r = (trail_r_tight if trail_r_tight is not None and profit_r >= trail_switch_r else trail_r)
                if side == 1:
                    pos["peak_price"]   = max(pos["peak_price"], bar["high"])
                    pos["current_stop"] = max(pos["current_stop"], pos["peak_price"] - eff_trail_r * initial_stop_dist)
                else:
                    pos["peak_price"]   = min(pos["peak_price"], bar["low"])
                    pos["current_stop"] = min(pos["current_stop"], pos["peak_price"] + eff_trail_r * initial_stop_dist)
            state["open_position"] = pos

    if hour == session_open_hour and bar_time.minute == 0:
        state.update({
            "or_open": float(bar["open"]), "or_close": float(bar["close"]),
            "or_high": float(bar["high"]), "or_low": float(bar["low"]),
            "or_recorded_date": today_str, "waiting_for_entry": True,
        })
        if vol_filter_threshold is not None:
            hist = state.get("or_vol_history", [])
            hist.append(float(bar.get("tick_volume", bar.get("volume", 0))))
            state["or_vol_history"] = hist[-(vol_filter_window + 1):]
        log(tag, f"OR: O={bar['open']:.2f} H={bar['high']:.2f} L={bar['low']:.2f} C={bar['close']:.2f}")

    elif (state.get("waiting_for_entry") and state["or_recorded_date"] == today_str
          and state["open_position"] is None):
        state["waiting_for_entry"] = False
        or_open, or_close = state["or_open"], state["or_close"]
        or_high, or_low   = state["or_high"], state["or_low"]
        or_range = or_high - or_low

        side = 1 if or_close > or_open else (-1 if or_close < or_open else None)

        if side is not None and min_or_body_ratio is not None and or_range > 0:
            if abs(or_close - or_open) / or_range < min_or_body_ratio:
                log(tag, f"Skipped: body ratio {abs(or_close-or_open)/or_range:.3f} < {min_or_body_ratio}")
                side = None

        if side is not None and vol_filter_threshold is not None:
            hist  = state.get("or_vol_history", [])
            prior = hist[:-1]
            if len(prior) >= vol_filter_window:
                import statistics
                median_vol  = statistics.median(prior[-vol_filter_window:])
                current_vol = hist[-1] if hist else 0
                ratio = current_vol / median_vol if median_vol > 0 else 0
                if ratio >= vol_filter_threshold:
                    log(tag, f"Skipped: vol ratio {ratio:.2f}x >= {vol_filter_threshold}x")
                    side = None
            else:
                log(tag, f"Vol filter: {len(prior)}/{vol_filter_window} bars, skipped")

        if side is not None:
            entry      = float(bar["open"])
            stop_price = or_low if side == 1 else or_high
            if (side == 1 and stop_price >= entry) or (side == -1 and stop_price <= entry):
                log(tag, f"Skipped: stop {stop_price:.2f} not behind entry {entry:.2f}")
                side = None

        if side is not None:
            stop_dist = abs(entry - stop_price)
            if stop_dist < entry * MIN_STOP_PCT:
                log(tag, f"Skipped: stop_dist {stop_dist:.2f} below floor")
            else:
                aum    = state["virtual_aum"]
                shares = float(np.floor(min(aum * RISK / stop_dist, MAX_LEV * aum / entry)))
                if shares <= 0:
                    log(tag, f"Skipped: size=0 aum=${aum:,.2f} stop_dist={stop_dist:.2f}")
                else:
                    log(tag, f"ENTRY: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                        f"stop={stop_price:.2f} size={shares} aum=${aum:,.2f}")
                    if not DRY_RUN:
                        log(tag, "  -> LIVE ORDER NOT YET IMPLEMENTED")
                    state["open_position"] = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": 0.0, "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open": state["or_open"], "or_close": state["or_close"],
                        "or_high": or_high, "or_low": or_low,
                        "risk_used": RISK,
                    }
        else:
            log(tag, "No signal today.")
    return state


# ---------------------------------------------------------------------------
# Close-breakout bar processor (CLOSEBREAK-W1, CLOSEBREAK-VOLFILT, V2)
# Step 1: record OR at 14:00
# Step 2: watch up to breakout_window bars for close through OR; record dist
# Step 3: enter at next bar open; V2 boosts size when dist < threshold
# ---------------------------------------------------------------------------

def process_bar_closebreak(tag, bar, state, session_open_hour, end_of_session_hour,
                            breakeven_trigger_r, trail_r, trail_r_tight, trail_switch_r,
                            min_or_body_ratio, close_break_stop_fraction, breakout_window=1,
                            vol_filter_threshold=None, vol_filter_window=20, min_or_range=None,
                            boost_dist_threshold=None, boost_vol_threshold=None,
                            boost_rvol_threshold=None, boost_rvol_window=20,
                            boost_risk_multiplier=2.0):
    bar_time = datetime.utcfromtimestamp(int(bar["time"]))
    bar_key  = bar_time.isoformat()
    if state["last_processed_bar"] == bar_key:
        return state
    state["last_processed_bar"] = bar_key
    hour      = bar_time.hour
    minute    = bar_time.minute
    today_str = bar_time.date().isoformat()

    if state["open_position"] is not None:
        pos               = state["open_position"]
        side              = pos["side"]
        current_stop      = pos["current_stop"]
        initial_stop_dist = pos["initial_stop_dist"]
        entry             = pos["entry"]

        if side == 1:
            pos["mae_r"] = max(pos["mae_r"], (entry - bar["low"])  / initial_stop_dist)
            pos["mfe_r"] = max(pos["mfe_r"], (bar["high"] - entry) / initial_stop_dist)
        else:
            pos["mae_r"] = max(pos["mae_r"], (bar["high"] - entry) / initial_stop_dist)
            pos["mfe_r"] = max(pos["mfe_r"], (entry - bar["low"])  / initial_stop_dist)

        hit_stop       = (side == 1 and bar["low"] <= current_stop) or \
                         (side == -1 and bar["high"] >= current_stop)
        is_session_end = hour >= end_of_session_hour

        if hit_stop or is_session_end:
            exit_price   = current_stop if hit_stop else bar["close"]
            pnl_per_unit = side * (exit_price - entry)
            dollar_pnl   = pnl_per_unit * pos["size"]
            state["virtual_aum"] += dollar_pnl
            reason = "stop hit" if hit_stop else "session end"
            log(tag, f"EXIT: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} exit={exit_price:.2f} "
                f"reason={reason} pnl={pnl_per_unit:.2f} size={pos['size']} "
                f"virtual_aum=${state['virtual_aum']:,.2f}")
            log_trade(tag, bar_time, pos, exit_price, reason, dollar_pnl, state["virtual_aum"])
            if not DRY_RUN:
                log(tag, "  -> LIVE ORDER NOT YET IMPLEMENTED")
            state["open_position"] = None
        else:
            if not pos["breakeven_triggered"]:
                if ((side == 1 and bar["high"] >= entry + breakeven_trigger_r * initial_stop_dist) or
                        (side == -1 and bar["low"] <= entry - breakeven_trigger_r * initial_stop_dist)):
                    pos["breakeven_triggered"] = True
                    pos["peak_price"] = bar["high"] if side == 1 else bar["low"]
                    log(tag, f"Trail trigger: peak_price={pos['peak_price']:.2f}")

            if pos["breakeven_triggered"]:
                profit_r    = side * (pos["peak_price"] - entry) / initial_stop_dist
                eff_trail_r = (trail_r_tight if trail_r_tight is not None and profit_r >= trail_switch_r else trail_r)
                if side == 1:
                    pos["peak_price"]   = max(pos["peak_price"], bar["high"])
                    pos["current_stop"] = max(pos["current_stop"], pos["peak_price"] - eff_trail_r * initial_stop_dist)
                else:
                    pos["peak_price"]   = min(pos["peak_price"], bar["low"])
                    pos["current_stop"] = min(pos["current_stop"], pos["peak_price"] + eff_trail_r * initial_stop_dist)
            state["open_position"] = pos

    # Step 1: record OR bar
    if hour == session_open_hour and minute == 0:
        state.update({
            "or_open": float(bar["open"]), "or_close": float(bar["close"]),
            "or_high": float(bar["high"]), "or_low": float(bar["low"]),
            "or_recorded_date": today_str,
            "waiting_for_breakout": True, "bars_watched": 0,
            "waiting_for_closebreak_entry": False, "closebreak_side": None,
            "closebreak_dist": None, "or_vol_ratio": None, "or_rvol": None,
        })
        if vol_filter_threshold is not None:
            hist = state.get("or_vol_history", [])
            hist.append(float(bar.get("tick_volume", bar.get("volume", 0))))
            state["or_vol_history"] = hist[-(vol_filter_window + 1):]
            prior = hist[:-1]
            if len(prior) >= vol_filter_window:
                import statistics
                median_vol = statistics.median(prior[-vol_filter_window:])
                current_vol = hist[-1] if hist else 0
                state["or_vol_ratio"] = current_vol / median_vol if median_vol > 0 else 0
        if boost_rvol_threshold is not None:
            import math
            or_ret = (float(bar["close"]) - float(bar["open"])) / float(bar["open"])
            rhist  = state.get("or_rvol_history", [])
            rhist.append(or_ret)
            state["or_rvol_history"] = rhist[-(boost_rvol_window + 1):]
            prior_r = rhist[:-1]
            if len(prior_r) >= boost_rvol_window:
                import statistics as _st
                std20 = _st.stdev(prior_r[-boost_rvol_window:])
                state["or_rvol"] = std20 * math.sqrt(252) * 100   # annualized %
        log(tag, f"OR: O={bar['open']:.2f} H={bar['high']:.2f} L={bar['low']:.2f} C={bar['close']:.2f}")

        or_range = state["or_high"] - state["or_low"]

        # min OR range filter
        if min_or_range is not None and or_range < min_or_range:
            log(tag, f"OR skipped: range {or_range:.1f} < min_or_range {min_or_range}")
            state["waiting_for_breakout"] = False

        # body ratio filter
        if state["waiting_for_breakout"] and min_or_body_ratio is not None and or_range > 0:
            or_body = abs(state["or_close"] - state["or_open"])
            if or_body / or_range < min_or_body_ratio:
                log(tag, f"OR skipped: body ratio {or_body/or_range:.3f} < {min_or_body_ratio}")
                state["waiting_for_breakout"] = False

        # volume filter
        if state["waiting_for_breakout"] and vol_filter_threshold is not None:
            hist  = state.get("or_vol_history", [])
            prior = hist[:-1]
            if len(prior) >= vol_filter_window:
                import statistics
                median_vol  = statistics.median(prior[-vol_filter_window:])
                current_vol = hist[-1] if hist else 0
                ratio = current_vol / median_vol if median_vol > 0 else 0
                if ratio >= vol_filter_threshold:
                    log(tag, f"OR skipped: vol ratio {ratio:.2f}x >= {vol_filter_threshold}x")
                    state["waiting_for_breakout"] = False
            else:
                log(tag, f"Vol filter: {len(prior)}/{vol_filter_window} bars, skipped")

    # Step 2: watch for breakout close
    elif (state.get("waiting_for_breakout") and
          state["or_recorded_date"] == today_str and
          state["open_position"] is None):
        state["bars_watched"] = state.get("bars_watched", 0) + 1
        or_high  = state["or_high"]
        or_low   = state["or_low"]
        or_range = or_high - or_low
        label    = f"{bar_time.strftime('%H:%M')} (bar {state['bars_watched']}/{breakout_window})"

        if bar["close"] > or_high:
            dist = (bar["close"] - or_high) / or_range if or_range > 0 else 0
            state.update({
                "waiting_for_breakout": False,
                "closebreak_side": 1,
                "waiting_for_closebreak_entry": True,
                "closebreak_dist": dist,
            })
            log(tag, f"Breakout LONG: {label} close={bar['close']:.2f} > OR_H={or_high:.2f} dist={dist:.3f}")
        elif bar["close"] < or_low:
            dist = (or_low - bar["close"]) / or_range if or_range > 0 else 0
            state.update({
                "waiting_for_breakout": False,
                "closebreak_side": -1,
                "waiting_for_closebreak_entry": True,
                "closebreak_dist": dist,
            })
            log(tag, f"Breakout SHORT: {label} close={bar['close']:.2f} < OR_L={or_low:.2f} dist={dist:.3f}")
        elif state["bars_watched"] >= breakout_window:
            state["waiting_for_breakout"] = False
            log(tag, f"No breakout in {breakout_window} bar(s)")
        else:
            log(tag, f"No breakout yet: {label} close={bar['close']:.2f} inside OR")

    # Step 3: enter at bar open after breakout confirmation
    elif (state.get("waiting_for_closebreak_entry") and
          state["or_recorded_date"] == today_str and
          state["open_position"] is None):
        state["waiting_for_closebreak_entry"] = False
        side     = state["closebreak_side"]
        or_high  = state["or_high"]
        or_low   = state["or_low"]
        or_range = or_high - or_low
        entry    = float(bar["open"])
        frac     = close_break_stop_fraction if close_break_stop_fraction is not None else 0.0
        stop_price = (or_low + frac * or_range) if side == 1 else (or_high - frac * or_range)

        if (side == 1 and stop_price >= entry) or (side == -1 and stop_price <= entry):
            log(tag, f"Skipped: stop {stop_price:.2f} not behind entry {entry:.2f}")
        else:
            stop_dist = abs(entry - stop_price)
            if stop_dist < entry * MIN_STOP_PCT:
                log(tag, f"Skipped: stop_dist {stop_dist:.2f} below floor")
            else:
                # V2/V3 sizing boost: 2× risk when dist<threshold OR vol>threshold
                dist        = state.get("closebreak_dist") or 1.0
                vol_ratio   = state.get("or_vol_ratio")
                or_rvol     = state.get("or_rvol")
                effective_risk = RISK
                dist_boost = boost_dist_threshold is not None and dist < boost_dist_threshold
                vol_boost  = boost_vol_threshold is not None and vol_ratio is not None and vol_ratio > boost_vol_threshold
                rvol_boost = boost_rvol_threshold is not None and or_rvol is not None and or_rvol < boost_rvol_threshold
                if dist_boost or vol_boost or rvol_boost:
                    effective_risk = RISK * boost_risk_multiplier
                    reason_parts = []
                    if dist_boost: reason_parts.append(f"dist={dist:.3f}<{boost_dist_threshold}")
                    if vol_boost:  reason_parts.append(f"vol={vol_ratio:.2f}x>{boost_vol_threshold}x")
                    if rvol_boost: reason_parts.append(f"rvol={or_rvol:.2f}%<{boost_rvol_threshold}%")
                    log(tag, f"Size boost: {' OR '.join(reason_parts)} → risk={effective_risk:.1%}")

                aum    = state["virtual_aum"]
                shares = float(np.floor(min(aum * effective_risk / stop_dist, MAX_LEV * aum / entry)))
                if shares <= 0:
                    log(tag, f"Skipped: size=0 aum=${aum:,.2f} stop_dist={stop_dist:.2f}")
                elif (side == 1 and bar["low"] <= stop_price) or (side == -1 and bar["high"] >= stop_price):
                    pnl_per_unit = side * (stop_price - entry)
                    dollar_pnl   = pnl_per_unit * shares
                    state["virtual_aum"] += dollar_pnl
                    log(tag, f"ENTRY+STOP on entry bar: {'LONG' if side==1 else 'SHORT'} "
                        f"entry={entry:.2f} stop={stop_price:.2f} size={shares} pnl={dollar_pnl:.2f}")
                    pos = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": 1.0, "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open": state["or_open"], "or_close": state["or_close"],
                        "or_high": or_high, "or_low": or_low,
                        "closebreak_dist": dist, "risk_used": effective_risk,
                    }
                    log_trade(tag, bar_time, pos, stop_price, "stop hit on entry bar", dollar_pnl, state["virtual_aum"])
                else:
                    log(tag, f"ENTRY: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                        f"stop={stop_price:.2f} (OR±{frac:.0%}) size={shares} "
                        f"risk={effective_risk:.1%} aum=${aum:,.2f}")
                    if not DRY_RUN:
                        log(tag, "  -> LIVE ORDER NOT YET IMPLEMENTED")
                    state["open_position"] = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": 0.0, "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open": state["or_open"], "or_close": state["or_close"],
                        "or_high": or_high, "or_low": or_low,
                        "closebreak_dist": dist, "risk_used": effective_risk,
                    }
    return state


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main_loop():
    states = {}
    for tag, cfg in STRATEGIES.items():
        loader = load_state_closebreak if cfg.get("close_breakout") else load_state
        states[tag] = loader(cfg["state_file"])
    last_keys = {tag: states[tag].get("last_processed_bar") for tag in STRATEGIES}

    log("SYS", f"=== ORB four-arm monitor starting === symbol={SYMBOL} DRY_RUN={DRY_RUN}")
    if DRY_RUN:
        log("SYS", "DRY_RUN=True: logging only, no real orders.")
    for tag, cfg in STRATEGIES.items():
        log("SYS", f"  {tag}: session={cfg['session_open_hour']}:00 "
            f"close_breakout={cfg.get('close_breakout', False)} "
            f"boost={cfg.get('boost_dist_threshold')} state={cfg['state_file']}")

    while True:
        if not mt5.initialize():
            log("SYS", f"MT5 connect failed: {mt5.last_error()}. Retry in {POLL_SECONDS}s.")
            time.sleep(POLL_SECONDS)
            continue
        if not mt5.symbol_select(SYMBOL, True):
            log("SYS", f"Symbol select failed: {mt5.last_error()}")
            time.sleep(POLL_SECONDS)
            continue

        for tag, cfg in STRATEGIES.items():
            bar = get_latest_closed_bar(SYMBOL, cfg["timeframe"])
            if bar is None:
                continue
            if cfg.get("close_breakout"):
                states[tag] = process_bar_closebreak(
                    tag, bar, states[tag],
                    cfg["session_open_hour"], cfg["end_of_session_hour"],
                    cfg["breakeven_trigger_r"], cfg["trail_r"],
                    cfg.get("trail_r_tight"), cfg.get("trail_switch_r", 1.0),
                    cfg.get("min_or_body_ratio"), cfg.get("close_break_stop_fraction"),
                    cfg.get("breakout_window", 1),
                    cfg.get("vol_filter_threshold"), cfg.get("vol_filter_window", 20),
                    cfg.get("min_or_range"),
                    cfg.get("boost_dist_threshold"), cfg.get("boost_vol_threshold"),
                    cfg.get("boost_rvol_threshold"), cfg.get("boost_rvol_window", 20),
                    cfg.get("boost_risk_multiplier", 2.0),
                )
            else:
                states[tag] = process_bar(
                    tag, bar, states[tag],
                    cfg["session_open_hour"], cfg["end_of_session_hour"],
                    cfg["breakeven_trigger_r"], cfg["trail_peak"], cfg["trail_r"],
                    cfg.get("trail_r_tight"), cfg.get("trail_switch_r", 2.0),
                    cfg.get("min_or_body_ratio"),
                    cfg.get("vol_filter_threshold"), cfg.get("vol_filter_window", 20),
                )
            if states[tag]["last_processed_bar"] != last_keys[tag]:
                save_state(cfg["state_file"], states[tag])
                last_keys[tag] = states[tag]["last_processed_bar"]

        mt5.shutdown()
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main_loop()
