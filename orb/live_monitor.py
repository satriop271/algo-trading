"""
Ten-arm ORB live monitor (M30 only — H1 arms on hold):
  CTRL-M30                — trailing_m30              (breakeven lock, control arm)
  TRAILPEAK-M30           — trail_peak_m30             (1R trailing peak)
  TIGHTRAIL-M30           — trail_tight_m30            (trail_peak + tighten to 0.25R once profit >= 2R)
  STEPTRAIL-M30           — trail_step_m30             (trail_peak + tighten to 0.25R once profit >= 1.5R)
  BODYSTEP-M30            — trail_step_body_m30        (STEPTRAIL + skip doji OR bars, body/range >= 0.20)
  BODYSTEP-VOLFILT-M30    — bodystep_volfilt_m30       (BODYSTEP + skip OR bars with vol > 1.5x 20d median)
  CLOSEBREAK-W1-M30       — close_breakout_m30         (close-breakout window=1, OR+35% stop)
  CLOSEBREAK-W2-M30       — close_breakout_w2_m30      (close-breakout window=2, OR+35% stop)
  CLOSEBREAK-W3-M30       — close_breakout_w3_m30      (close-breakout window=3, OR+35% stop)
  CLOSEBREAK-VOLFILT-M30  — closebreak_volfilt_m30     (CLOSEBREAK-W1 + skip OR bars with vol > 2.0x 20d median)

CTRL-M30 is the live reference. H1 arms are paused pending further research.
Do not treat the arms as independent strategies.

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
from orb.configs import (TRAILING_M30, TRAIL_PEAK_M30, TRAIL_TIGHT_M30, TRAIL_STEP_M30,
                         TRAIL_STEP_BODY_M30, CLOSE_BREAKOUT_M30, CLOSE_BREAKOUT_W2_M30,
                         CLOSE_BREAKOUT_W3_M30, BODYSTEP_VOLFILT_M30, CLOSEBREAK_VOLFILT_M30)

# ---------------------------------------------------------------------------
# Safety flag — default TRUE, must be explicitly overridden on the command line
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--dry-run", default="true", choices=["true", "false"],
                    help="true (default) = log only, false = live orders")
args = parser.parse_args()
DRY_RUN = args.dry_run.lower() != "false"

# ---------------------------------------------------------------------------
# Constants shared across all four arms
# ---------------------------------------------------------------------------
SYMBOL       = TRAILING_M30["symbol"]
RISK         = TRAILING_M30["risk"]
MAX_LEV      = TRAILING_M30["max_lev"]
MIN_STOP_PCT = 0.0015
POLL_SECONDS = 60
LOG_FILE     = "orb_quad_live_log.txt"

TF_MAP = {"M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1}

# ---------------------------------------------------------------------------
# Four strategy arms — each gets its own state file and log tag
# Control arms (CTRL-*): breakeven lock — the live reference baseline
# Experiment arms (EXP-*): 1R trailing peak — the variant under evaluation
# ---------------------------------------------------------------------------
STRATEGIES = {
    "CTRL-M30": {
        "timeframe":            TF_MAP["M30"],
        "session_open_hour":    TRAILING_M30["session_open_hour"],
        "end_of_session_hour":  TRAILING_M30["end_of_session_hour"],
        "breakeven_trigger_r":  TRAILING_M30["breakeven_trigger_r"],
        "trail_peak":           False,
        "trail_r":              1.0,
        "stop_fraction":        None,
        "state_file":           "orb_state_ctrl_m30.json",
        "role":                 "CONTROL",
    },
    "TRAILPEAK-M30": {
        "timeframe":            TF_MAP["M30"],
        "session_open_hour":    TRAIL_PEAK_M30["session_open_hour"],
        "end_of_session_hour":  TRAIL_PEAK_M30["end_of_session_hour"],
        "breakeven_trigger_r":  TRAIL_PEAK_M30["breakeven_trigger_r"],
        "trail_peak":           True,
        "trail_r":              TRAIL_PEAK_M30["trail_r"],
        "stop_fraction":        None,
        "state_file":           "orb_state_trailpeak_m30.json",
        "role":                 "EXPERIMENT",
    },
    "TIGHTRAIL-M30": {
        "timeframe":            TF_MAP["M30"],
        "session_open_hour":    TRAIL_TIGHT_M30["session_open_hour"],
        "end_of_session_hour":  TRAIL_TIGHT_M30["end_of_session_hour"],
        "breakeven_trigger_r":  TRAIL_TIGHT_M30["breakeven_trigger_r"],
        "trail_peak":           True,
        "trail_r":              TRAIL_TIGHT_M30["trail_r"],
        "trail_r_tight":        TRAIL_TIGHT_M30["trail_r_tight"],
        "trail_switch_r":       TRAIL_TIGHT_M30["trail_switch_r"],
        "trail_steps":          None,
        "stop_fraction":        None,
        "state_file":           "orb_state_tightrail_m30.json",
        "role":                 "EXPERIMENT",
    },
    "STEPTRAIL-M30": {
        "timeframe":            TF_MAP["M30"],
        "session_open_hour":    TRAIL_STEP_M30["session_open_hour"],
        "end_of_session_hour":  TRAIL_STEP_M30["end_of_session_hour"],
        "breakeven_trigger_r":  TRAIL_STEP_M30["breakeven_trigger_r"],
        "trail_peak":           True,
        "trail_r":              TRAIL_STEP_M30["trail_r"],
        "trail_r_tight":        TRAIL_STEP_M30["trail_r_tight"],
        "trail_switch_r":       TRAIL_STEP_M30["trail_switch_r"],
        "trail_steps":          None,
        "min_or_body_ratio":    None,
        "stop_fraction":        None,
        "state_file":           "orb_state_steptrail_m30.json",
        "role":                 "EXPERIMENT",
    },
    "BODYSTEP-M30": {
        "timeframe":            TF_MAP["M30"],
        "session_open_hour":    TRAIL_STEP_BODY_M30["session_open_hour"],
        "end_of_session_hour":  TRAIL_STEP_BODY_M30["end_of_session_hour"],
        "breakeven_trigger_r":  TRAIL_STEP_BODY_M30["breakeven_trigger_r"],
        "trail_peak":           True,
        "trail_r":              TRAIL_STEP_BODY_M30["trail_r"],
        "trail_r_tight":        TRAIL_STEP_BODY_M30["trail_r_tight"],
        "trail_switch_r":       TRAIL_STEP_BODY_M30["trail_switch_r"],
        "trail_steps":          None,
        "min_or_body_ratio":    TRAIL_STEP_BODY_M30["min_or_body_ratio"],
        "stop_fraction":        None,
        "state_file":           "orb_state_bodystep_m30.json",
        "role":                 "EXPERIMENT",
    },
    # CLOSEBREAK arms use process_bar_closebreak — different state machine:
    # watches 14:30 bar (w=1), 15:00 bar (w=2), or 15:30 bar (w=3) for close through OR
    "CLOSEBREAK-W1-M30": {
        "timeframe":                 TF_MAP["M30"],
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
        "role":                      "EXPERIMENT",
        "close_breakout":            True,
    },
    "CLOSEBREAK-W2-M30": {
        "timeframe":                 TF_MAP["M30"],
        "session_open_hour":         CLOSE_BREAKOUT_W2_M30["session_open_hour"],
        "end_of_session_hour":       CLOSE_BREAKOUT_W2_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSE_BREAKOUT_W2_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSE_BREAKOUT_W2_M30["trail_r"],
        "trail_r_tight":             CLOSE_BREAKOUT_W2_M30["trail_r_tight"],
        "trail_switch_r":            CLOSE_BREAKOUT_W2_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSE_BREAKOUT_W2_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSE_BREAKOUT_W2_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSE_BREAKOUT_W2_M30["breakout_window"],
        "state_file":                "orb_state_closebreak_w2_m30.json",
        "role":                      "EXPERIMENT",
        "close_breakout":            True,
    },
    "CLOSEBREAK-W3-M30": {
        "timeframe":                 TF_MAP["M30"],
        "session_open_hour":         CLOSE_BREAKOUT_W3_M30["session_open_hour"],
        "end_of_session_hour":       CLOSE_BREAKOUT_W3_M30["end_of_session_hour"],
        "breakeven_trigger_r":       CLOSE_BREAKOUT_W3_M30["breakeven_trigger_r"],
        "trail_r":                   CLOSE_BREAKOUT_W3_M30["trail_r"],
        "trail_r_tight":             CLOSE_BREAKOUT_W3_M30["trail_r_tight"],
        "trail_switch_r":            CLOSE_BREAKOUT_W3_M30["trail_switch_r"],
        "min_or_body_ratio":         CLOSE_BREAKOUT_W3_M30["min_or_body_ratio"],
        "close_break_stop_fraction": CLOSE_BREAKOUT_W3_M30["close_break_stop_fraction"],
        "breakout_window":           CLOSE_BREAKOUT_W3_M30["breakout_window"],
        "state_file":                "orb_state_closebreak_w3_m30.json",
        "role":                      "EXPERIMENT",
        "close_breakout":            True,
    },
    "BODYSTEP-VOLFILT-M30": {
        "timeframe":             TF_MAP["M30"],
        "session_open_hour":     BODYSTEP_VOLFILT_M30["session_open_hour"],
        "end_of_session_hour":   BODYSTEP_VOLFILT_M30["end_of_session_hour"],
        "breakeven_trigger_r":   BODYSTEP_VOLFILT_M30["breakeven_trigger_r"],
        "trail_peak":            True,
        "trail_r":               BODYSTEP_VOLFILT_M30["trail_r"],
        "trail_r_tight":         BODYSTEP_VOLFILT_M30["trail_r_tight"],
        "trail_switch_r":        BODYSTEP_VOLFILT_M30["trail_switch_r"],
        "trail_steps":           None,
        "min_or_body_ratio":     BODYSTEP_VOLFILT_M30["min_or_body_ratio"],
        "stop_fraction":         None,
        "vol_filter_threshold":  BODYSTEP_VOLFILT_M30["vol_filter_threshold"],
        "vol_filter_window":     BODYSTEP_VOLFILT_M30["vol_filter_window"],
        "state_file":            "orb_state_bodystep_volfilt_m30.json",
        "role":                  "EXPERIMENT",
    },
    "CLOSEBREAK-VOLFILT-M30": {
        "timeframe":                 TF_MAP["M30"],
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
        "state_file":                "orb_state_closebreak_volfilt_m30.json",
        "role":                      "EXPERIMENT",
        "close_breakout":            True,
    },
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

TRADE_LOG = "trade_log.csv"
_TRADE_LOG_HEADER = [
    "timestamp", "arm", "date", "side", "entry", "exit", "stop",
    "size", "stop_dist", "pnl_per_unit", "r_multiple",
    "dollar_pnl", "virtual_aum", "breakeven_triggered", "reason",
    "mae_r", "mfe_r",
    "entry_bar_time",
    "or_open", "or_close", "or_high", "or_low", "or_range",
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
    }
    with open(TRADE_LOG, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_TRADE_LOG_HEADER)
        if write_header:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def load_state(state_file):
    if os.path.exists(state_file):
        with open(state_file) as f:
            return json.load(f)
    return {
        "last_processed_bar": None, "open_position": None,
        "or_open": None, "or_close": None, "or_high": None, "or_low": None,
        "or_recorded_date": None, "waiting_for_entry": False,
        "virtual_aum": 25000.0,
        "or_vol_history": [],   # rolling list of past OR bar volumes for vol filter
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
# Core bar processing
# datetime.utcfromtimestamp() is intentional (matches backtest UTC convention)
# waiting_for_entry flag is intentional (hour-only checks break on M30)
# peak_price is stored in open_position state for trail_peak arms
# ---------------------------------------------------------------------------

def process_bar(tag, bar, state, session_open_hour, end_of_session_hour,
                breakeven_trigger_r, trail_peak, trail_r, stop_fraction=None,
                trail_r_tight=None, trail_switch_r=2.0, trail_steps=None,
                min_or_body_ratio=None, vol_filter_threshold=None, vol_filter_window=20):
    bar_time = datetime.utcfromtimestamp(int(bar["time"]))
    bar_key  = bar_time.isoformat()

    if state["last_processed_bar"] == bar_key:
        return state

    state["last_processed_bar"] = bar_key
    hour      = bar_time.hour
    today_str = bar_time.date().isoformat()

    # --- manage open position ---
    if state["open_position"] is not None:
        pos                 = state["open_position"]
        side              = pos["side"]
        current_stop      = pos["current_stop"]
        initial_stop_dist = pos["initial_stop_dist"]
        entry             = pos["entry"]

        # update MAE/MFE in R before exit check
        if side == 1:
            adverse   = (entry - bar["low"])  / initial_stop_dist
            favorable = (bar["high"] - entry) / initial_stop_dist
        else:
            adverse   = (bar["high"] - entry) / initial_stop_dist
            favorable = (entry - bar["low"])  / initial_stop_dist
        pos["mae_r"] = max(pos["mae_r"], adverse)
        pos["mfe_r"] = max(pos["mfe_r"], favorable)

        hit_stop       = (side == 1 and bar["low"] <= current_stop) or \
                         (side == -1 and bar["high"] >= current_stop)
        is_session_end = hour >= end_of_session_hour

        if hit_stop or is_session_end:
            exit_price   = current_stop if hit_stop else bar["close"]
            pnl_per_unit = side * (exit_price - entry)
            dollar_pnl   = pnl_per_unit * pos["size"]
            state["virtual_aum"] += dollar_pnl
            reason = "stop hit" if hit_stop else "session end"
            log(tag, f"EXIT: side={'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                f"exit={exit_price:.2f} reason={reason} pnl_per_unit={pnl_per_unit:.2f} "
                f"size={pos['size']} breakeven_was_triggered={pos['breakeven_triggered']} "
                f"virtual_aum now ${state['virtual_aum']:,.2f}")
            log_trade(tag, bar_time, pos, exit_price, reason, dollar_pnl, state["virtual_aum"])
            if not DRY_RUN:
                log(tag, "  -> LIVE ORDER PLACEMENT NOT YET IMPLEMENTED. Add mt5.order_send() close logic here.")
            state["open_position"] = None
        else:
            if not pos["breakeven_triggered"]:
                triggered = (
                    (side == 1 and bar["high"] >= entry + breakeven_trigger_r * initial_stop_dist) or
                    (side == -1 and bar["low"]  <= entry - breakeven_trigger_r * initial_stop_dist)
                )
                if triggered:
                    pos["breakeven_triggered"] = True
                    if trail_peak:
                        pos["peak_price"] = bar["high"] if side == 1 else bar["low"]
                        log(tag, f"Trail-peak trigger: peak_price set to {pos['peak_price']:.2f}")
                    else:
                        pos["current_stop"] = entry
                        log(tag, f"Breakeven triggered: stop locked at entry ({entry:.2f})")

            if pos["breakeven_triggered"] and trail_peak:
                profit_r = side * (pos["peak_price"] - entry) / initial_stop_dist
                if trail_steps:
                    eff_trail_r = trail_r
                    for thresh, r in sorted(trail_steps):
                        if profit_r >= thresh:
                            eff_trail_r = r
                else:
                    eff_trail_r = (trail_r_tight if (trail_r_tight is not None and profit_r >= trail_switch_r) else trail_r)
                if side == 1:
                    pos["peak_price"]   = max(pos["peak_price"], bar["high"])
                    new_stop            = pos["peak_price"] - eff_trail_r * initial_stop_dist
                    pos["current_stop"] = max(pos["current_stop"], new_stop)
                else:
                    pos["peak_price"]   = min(pos["peak_price"], bar["low"])
                    new_stop            = pos["peak_price"] + eff_trail_r * initial_stop_dist
                    pos["current_stop"] = min(pos["current_stop"], new_stop)

            state["open_position"] = pos

    # --- opening range recording ---
    minute = bar_time.minute
    if hour == session_open_hour and minute == 0:
        state["or_open"]           = float(bar["open"])
        state["or_close"]          = float(bar["close"])
        state["or_high"]           = float(bar["high"])
        state["or_low"]            = float(bar["low"])
        state["or_recorded_date"]  = today_str
        state["waiting_for_entry"] = True
        # update rolling OR volume history (keep last vol_filter_window+1 entries shifted)
        if vol_filter_threshold is not None:
            hist = state.get("or_vol_history", [])
            hist.append(float(bar.get("tick_volume", bar.get("volume", 0))))
            state["or_vol_history"] = hist[-(vol_filter_window + 1):]
        log(tag, f"OR recorded {today_str}: open={bar['open']:.2f} close={bar['close']:.2f} "
            f"high={bar['high']:.2f} low={bar['low']:.2f}")

    # --- entry on the bar after the OR ---
    elif (state.get("waiting_for_entry") and state["or_recorded_date"] == today_str
          and state["open_position"] is None):
        state["waiting_for_entry"] = False
        or_open, or_close = state["or_open"], state["or_close"]
        or_high, or_low   = state["or_high"], state["or_low"]

        side = None
        or_range = or_high - or_low
        if or_close > or_open:
            side = 1
            stop_price = (or_low + stop_fraction * or_range) if stop_fraction is not None else or_low
        elif or_close < or_open:
            side = -1
            stop_price = (or_high - stop_fraction * or_range) if stop_fraction is not None else or_high

        # body ratio filter — skip doji OR bars
        if side is not None and min_or_body_ratio is not None:
            or_body = abs(or_close - or_open)
            if or_range > 0 and or_body / or_range < min_or_body_ratio:
                log(tag, f"Signal skipped: OR body ratio {or_body/or_range:.3f} < {min_or_body_ratio} (doji bar)")
                side = None

        # volume filter — skip if OR bar volume > threshold × rolling median of prior N bars
        if side is not None and vol_filter_threshold is not None:
            hist = state.get("or_vol_history", [])
            # hist includes today's volume appended at OR recording time; prior N = hist[:-1]
            prior = hist[:-1]
            if len(prior) >= vol_filter_window:
                import statistics
                median_vol = statistics.median(prior[-vol_filter_window:])
                current_vol = hist[-1] if hist else 0
                ratio = current_vol / median_vol if median_vol > 0 else 0
                if ratio >= vol_filter_threshold:
                    log(tag, f"Signal skipped: OR vol ratio {ratio:.2f}x >= {vol_filter_threshold}x (high-volume day)")
                    side = None
            else:
                log(tag, f"Vol filter: only {len(prior)} prior bars (need {vol_filter_window}), filter skipped")

        if side is not None:
            entry     = float(bar["open"])
            # guard: frac stop must remain on the losing side of entry
            if side == 1 and stop_price >= entry:
                log(tag, f"Signal skipped: frac stop {stop_price:.2f} >= entry {entry:.2f}")
                side = None
            elif side == -1 and stop_price <= entry:
                log(tag, f"Signal skipped: frac stop {stop_price:.2f} <= entry {entry:.2f}")
                side = None

        if side is not None:
            stop_dist = abs(entry - stop_price)
            if stop_dist >= entry * MIN_STOP_PCT:
                aum    = state["virtual_aum"]
                shares = float(np.floor(min(aum * RISK / stop_dist, MAX_LEV * aum / entry)))
                if shares <= 0:
                    log(tag, f"Signal skipped: size rounds to 0 (equity=${aum:,.2f} stop_dist={stop_dist:.2f})")
                elif (side == 1 and bar["low"] <= stop_price) or (side == -1 and bar["high"] >= stop_price):
                    # stop breached on the entry bar itself — enter and immediately exit at stop
                    mae_r = (stop_price - entry) / stop_dist if side == 1 else (entry - stop_price) / stop_dist
                    pnl_per_unit = side * (stop_price - entry)
                    dollar_pnl   = pnl_per_unit * shares
                    state["virtual_aum"] += dollar_pnl
                    log(tag, f"ENTRY+STOP on entry bar: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                        f"stop={stop_price:.2f} size={shares} — stopped out immediately, pnl={dollar_pnl:.2f}")
                    pos = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": abs(mae_r), "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open":  state["or_open"],  "or_close": state["or_close"],
                        "or_high":  state["or_high"],  "or_low":   state["or_low"],
                    }
                    log_trade(tag, bar_time, pos, stop_price, "stop hit on entry bar", dollar_pnl, state["virtual_aum"])
                else:
                    log(tag, f"ENTRY: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                        f"stop={stop_price:.2f} size={shares} equity=${aum:,.2f}")
                    if not DRY_RUN:
                        log(tag, "  -> LIVE ORDER PLACEMENT NOT YET IMPLEMENTED. Add mt5.order_send() open logic here.")
                    state["open_position"] = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": 0.0, "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open":  state["or_open"],  "or_close": state["or_close"],
                        "or_high":  state["or_high"],  "or_low":   state["or_low"],
                    }
            else:
                log(tag, f"Signal skipped: stop_dist {stop_dist:.2f} below floor ({entry * MIN_STOP_PCT:.2f})")
        else:
            log(tag, "OR flat (open == close), no signal today.")

    return state


# ---------------------------------------------------------------------------
# Close-breakout bar processor — different state machine from process_bar:
#   14:00 bar → record OR, set waiting_for_breakout=True
#   14:30 bar → if close breaks OR high/low, set waiting_for_closebreak_entry=True
#   15:00 bar → enter at open, stop = OR_low + frac*OR_range (LONG) or inverse (SHORT)
# ---------------------------------------------------------------------------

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
        "virtual_aum": 25000.0,
        "or_vol_history": [],   # rolling list of past OR bar volumes for vol filter
    }


def process_bar_closebreak(tag, bar, state, session_open_hour, end_of_session_hour,
                            breakeven_trigger_r, trail_r, trail_r_tight, trail_switch_r,
                            min_or_body_ratio, close_break_stop_fraction, breakout_window=1,
                            vol_filter_threshold=None, vol_filter_window=20):
    bar_time = datetime.utcfromtimestamp(int(bar["time"]))
    bar_key  = bar_time.isoformat()

    if state["last_processed_bar"] == bar_key:
        return state

    state["last_processed_bar"] = bar_key
    hour      = bar_time.hour
    minute    = bar_time.minute
    today_str = bar_time.date().isoformat()

    # --- manage open position (same trail logic as standard arms) ---
    if state["open_position"] is not None:
        pos               = state["open_position"]
        side              = pos["side"]
        current_stop      = pos["current_stop"]
        initial_stop_dist = pos["initial_stop_dist"]
        entry             = pos["entry"]

        if side == 1:
            adverse   = (entry - bar["low"])  / initial_stop_dist
            favorable = (bar["high"] - entry) / initial_stop_dist
        else:
            adverse   = (bar["high"] - entry) / initial_stop_dist
            favorable = (entry - bar["low"])  / initial_stop_dist
        pos["mae_r"] = max(pos["mae_r"], adverse)
        pos["mfe_r"] = max(pos["mfe_r"], favorable)

        hit_stop       = (side == 1 and bar["low"] <= current_stop) or \
                         (side == -1 and bar["high"] >= current_stop)
        is_session_end = hour >= end_of_session_hour

        if hit_stop or is_session_end:
            exit_price   = current_stop if hit_stop else bar["close"]
            pnl_per_unit = side * (exit_price - entry)
            dollar_pnl   = pnl_per_unit * pos["size"]
            state["virtual_aum"] += dollar_pnl
            reason = "stop hit" if hit_stop else "session end"
            log(tag, f"EXIT: side={'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                f"exit={exit_price:.2f} reason={reason} pnl_per_unit={pnl_per_unit:.2f} "
                f"size={pos['size']} virtual_aum now ${state['virtual_aum']:,.2f}")
            log_trade(tag, bar_time, pos, exit_price, reason, dollar_pnl, state["virtual_aum"])
            if not DRY_RUN:
                log(tag, "  -> LIVE ORDER PLACEMENT NOT YET IMPLEMENTED.")
            state["open_position"] = None
        else:
            if not pos["breakeven_triggered"]:
                triggered = (
                    (side == 1 and bar["high"] >= entry + breakeven_trigger_r * initial_stop_dist) or
                    (side == -1 and bar["low"]  <= entry - breakeven_trigger_r * initial_stop_dist)
                )
                if triggered:
                    pos["breakeven_triggered"] = True
                    pos["peak_price"] = bar["high"] if side == 1 else bar["low"]
                    log(tag, f"Trail-peak trigger: peak_price set to {pos['peak_price']:.2f}")

            if pos["breakeven_triggered"]:
                profit_r   = side * (pos["peak_price"] - entry) / initial_stop_dist
                eff_trail_r = (trail_r_tight if (trail_r_tight is not None and profit_r >= trail_switch_r) else trail_r)
                if side == 1:
                    pos["peak_price"]   = max(pos["peak_price"], bar["high"])
                    new_stop            = pos["peak_price"] - eff_trail_r * initial_stop_dist
                    pos["current_stop"] = max(pos["current_stop"], new_stop)
                else:
                    pos["peak_price"]   = min(pos["peak_price"], bar["low"])
                    new_stop            = pos["peak_price"] + eff_trail_r * initial_stop_dist
                    pos["current_stop"] = min(pos["current_stop"], new_stop)

            state["open_position"] = pos

    # --- step 1: record OR bar at session open (14:00) ---
    if hour == session_open_hour and minute == 0:
        state["or_open"]                      = float(bar["open"])
        state["or_close"]                     = float(bar["close"])
        state["or_high"]                      = float(bar["high"])
        state["or_low"]                       = float(bar["low"])
        state["or_recorded_date"]             = today_str
        state["waiting_for_breakout"]         = True
        state["bars_watched"]                 = 0
        state["waiting_for_closebreak_entry"] = False
        state["closebreak_side"]              = None
        # update rolling OR volume history
        if vol_filter_threshold is not None:
            hist = state.get("or_vol_history", [])
            hist.append(float(bar.get("tick_volume", bar.get("volume", 0))))
            state["or_vol_history"] = hist[-(vol_filter_window + 1):]
        log(tag, f"OR recorded {today_str}: O={bar['open']:.2f} H={bar['high']:.2f} "
            f"L={bar['low']:.2f} C={bar['close']:.2f}")

        # body ratio filter on OR bar
        or_range = state["or_high"] - state["or_low"]
        if min_or_body_ratio is not None and or_range > 0:
            or_body = abs(state["or_close"] - state["or_open"])
            if or_body / or_range < min_or_body_ratio:
                log(tag, f"OR skipped: body ratio {or_body/or_range:.3f} < {min_or_body_ratio} (doji)")
                state["waiting_for_breakout"] = False

        # volume filter on OR bar
        if state["waiting_for_breakout"] and vol_filter_threshold is not None:
            hist = state.get("or_vol_history", [])
            prior = hist[:-1]
            if len(prior) >= vol_filter_window:
                import statistics
                median_vol = statistics.median(prior[-vol_filter_window:])
                current_vol = hist[-1] if hist else 0
                ratio = current_vol / median_vol if median_vol > 0 else 0
                if ratio >= vol_filter_threshold:
                    log(tag, f"OR skipped: vol ratio {ratio:.2f}x >= {vol_filter_threshold}x (high-volume day)")
                    state["waiting_for_breakout"] = False
            else:
                log(tag, f"Vol filter: only {len(prior)} prior bars (need {vol_filter_window}), filter skipped")

    # --- step 2: watch up to breakout_window bars for a close through OR ---
    elif (state.get("waiting_for_breakout") and
          state["or_recorded_date"] == today_str and
          state["open_position"] is None):
        state["bars_watched"] = state.get("bars_watched", 0) + 1
        or_high = state["or_high"]
        or_low  = state["or_low"]
        bar_label = f"{bar_time.strftime('%H:%M')} (bar {state['bars_watched']}/{breakout_window})"
        if bar["close"] > or_high:
            state["waiting_for_breakout"]         = False
            state["closebreak_side"]              = 1
            state["waiting_for_closebreak_entry"] = True
            log(tag, f"Breakout LONG: {bar_label} closed {bar['close']:.2f} > OR high {or_high:.2f}")
        elif bar["close"] < or_low:
            state["waiting_for_breakout"]         = False
            state["closebreak_side"]              = -1
            state["waiting_for_closebreak_entry"] = True
            log(tag, f"Breakout SHORT: {bar_label} closed {bar['close']:.2f} < OR low {or_low:.2f}")
        elif state["bars_watched"] >= breakout_window:
            state["waiting_for_breakout"] = False
            log(tag, f"No breakout in {breakout_window} bar(s): last close {bar['close']:.2f} inside OR [{or_low:.2f}, {or_high:.2f}]")
        else:
            log(tag, f"No breakout yet: {bar_label} close {bar['close']:.2f} inside OR [{or_low:.2f}, {or_high:.2f}]")

    # --- step 3: enter at 15:00 open (bar after breakout bar) ---
    elif (state.get("waiting_for_closebreak_entry") and
          state["or_recorded_date"] == today_str and
          state["open_position"] is None):
        state["waiting_for_closebreak_entry"] = False
        side     = state["closebreak_side"]
        or_high  = state["or_high"]
        or_low   = state["or_low"]
        or_range = or_high - or_low
        entry    = float(bar["open"])

        frac = close_break_stop_fraction if close_break_stop_fraction is not None else 0.0
        if side == 1:
            stop_price = or_low + frac * or_range
        else:
            stop_price = or_high - frac * or_range

        # guard: stop must be on losing side of entry
        if (side == 1 and stop_price >= entry) or (side == -1 and stop_price <= entry):
            log(tag, f"Signal skipped: stop {stop_price:.2f} not behind entry {entry:.2f}")
        else:
            stop_dist = abs(entry - stop_price)
            if stop_dist < entry * MIN_STOP_PCT:
                log(tag, f"Signal skipped: stop_dist {stop_dist:.2f} below floor")
            else:
                aum    = state["virtual_aum"]
                shares = float(np.floor(min(aum * RISK / stop_dist, MAX_LEV * aum / entry)))
                if shares <= 0:
                    log(tag, f"Signal skipped: size rounds to 0 (equity=${aum:,.2f} stop_dist={stop_dist:.2f})")
                elif (side == 1 and bar["low"] <= stop_price) or (side == -1 and bar["high"] >= stop_price):
                    pnl_per_unit = side * (stop_price - entry)
                    dollar_pnl   = pnl_per_unit * shares
                    state["virtual_aum"] += dollar_pnl
                    log(tag, f"ENTRY+STOP on entry bar: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                        f"stop={stop_price:.2f} size={shares} — stopped immediately, pnl={dollar_pnl:.2f}")
                    pos = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": stop_dist / stop_dist, "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open": state["or_open"], "or_close": state["or_close"],
                        "or_high": or_high, "or_low": or_low,
                    }
                    log_trade(tag, bar_time, pos, stop_price, "stop hit on entry bar", dollar_pnl, state["virtual_aum"])
                else:
                    log(tag, f"ENTRY: {'LONG' if side==1 else 'SHORT'} entry={entry:.2f} "
                        f"stop={stop_price:.2f} (OR+{frac:.0%}) stop_dist={stop_dist:.0f} "
                        f"size={shares} equity=${aum:,.2f}")
                    if not DRY_RUN:
                        log(tag, "  -> LIVE ORDER PLACEMENT NOT YET IMPLEMENTED.")
                    state["open_position"] = {
                        "side": side, "entry": entry, "current_stop": stop_price,
                        "initial_stop_dist": stop_dist, "size": shares,
                        "breakeven_triggered": False, "peak_price": entry,
                        "mae_r": 0.0, "mfe_r": 0.0,
                        "entry_bar_time": int(bar["time"]),
                        "or_open": state["or_open"], "or_close": state["or_close"],
                        "or_high": or_high, "or_low": or_low,
                    }

    return state


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main_loop():
    states = {}
    for tag, cfg in STRATEGIES.items():
        if cfg.get("close_breakout"):
            states[tag] = load_state_closebreak(cfg["state_file"])
        else:
            states[tag] = load_state(cfg["state_file"])
    last_keys = {tag: states[tag].get("last_processed_bar") for tag in STRATEGIES}

    log("SYS", f"=== ORB eight-arm monitor starting (M30 only) === symbol={SYMBOL} DRY_RUN={DRY_RUN}")
    if DRY_RUN:
        log("SYS", "DRY_RUN=True: logging only, no real orders.")
    log("SYS", "Arms: CTRL-M30=breakeven-lock(ref) | TRAILPEAK=trail1R | TIGHTRAIL=0.25R@2R | STEPTRAIL=0.25R@1.5R | BODYSTEP=STEPTRAIL+body>=0.20 | CLOSEBREAK=close-breakout+OR+35%stop. H1 on hold.")
    for tag, cfg in STRATEGIES.items():
        log("SYS", f"  [{cfg['role']:10s}] {tag}: session={cfg['session_open_hour']}:00 "
            f"close_breakout={cfg.get('close_breakout', False)}")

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
            if bar is not None:
                if cfg.get("close_breakout"):
                    states[tag] = process_bar_closebreak(
                        tag, bar, states[tag],
                        cfg["session_open_hour"], cfg["end_of_session_hour"],
                        cfg["breakeven_trigger_r"], cfg["trail_r"],
                        cfg.get("trail_r_tight"), cfg.get("trail_switch_r", 1.0),
                        cfg.get("min_or_body_ratio"),
                        cfg.get("close_break_stop_fraction"),
                        cfg.get("breakout_window", 1),
                        cfg.get("vol_filter_threshold"),
                        cfg.get("vol_filter_window", 20),
                    )
                else:
                    states[tag] = process_bar(
                        tag, bar, states[tag],
                        cfg["session_open_hour"], cfg["end_of_session_hour"],
                        cfg["breakeven_trigger_r"], cfg["trail_peak"], cfg["trail_r"],
                        cfg.get("stop_fraction"),
                        cfg.get("trail_r_tight"), cfg.get("trail_switch_r", 2.0),
                        cfg.get("trail_steps"),
                        cfg.get("min_or_body_ratio"),
                        cfg.get("vol_filter_threshold"),
                        cfg.get("vol_filter_window", 20),
                    )
                if states[tag]["last_processed_bar"] != last_keys[tag]:
                    save_state(cfg["state_file"], states[tag])
                    last_keys[tag] = states[tag]["last_processed_bar"]

        mt5.shutdown()
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main_loop()
