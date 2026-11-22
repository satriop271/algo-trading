import csv
import os
from datetime import datetime

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# MT5 data loading
# ---------------------------------------------------------------------------

def load_mt5_data(symbol, timeframe_label, start_date=None):
    import MetaTrader5 as mt5
    tf_map = {
        "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1,
        "D1": mt5.TIMEFRAME_D1,
    }
    if timeframe_label not in tf_map:
        raise ValueError(f"Unknown timeframe: {timeframe_label}")

    if not mt5.initialize():
        raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")
    if not mt5.symbol_select(symbol, True):
        mt5.shutdown()
        raise RuntimeError(f"Symbol select failed: {mt5.last_error()}")

    info = mt5.symbol_info(symbol)
    spread_cost_per_unit = info.point * info.spread

    all_chunks = []
    pos = 0
    while True:
        rates = mt5.copy_rates_from_pos(symbol, tf_map[timeframe_label], pos, 99000)
        if rates is None or len(rates) == 0:
            break
        all_chunks.append(pd.DataFrame(rates))
        if len(rates) < 99000:
            break
        pos += 99000
        if pos > 2_000_000:
            break
    mt5.shutdown()

    df = pd.concat(all_chunks, ignore_index=True)
    df = df.drop_duplicates(subset="time").sort_values("time").reset_index(drop=True)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time")
    df = df.rename(columns={"tick_volume": "volume"})
    df = df[["open", "high", "low", "close", "volume"]].dropna()

    if start_date:
        df = df[df.index >= start_date]
        print(f"Loaded {len(df)} {timeframe_label} bars from {start_date}: {df.index.min()} to {df.index.max()}")
    else:
        print(f"Loaded {len(df)} {timeframe_label} bars: {df.index.min()} to {df.index.max()}")

    return df, spread_cost_per_unit


def detect_session_hour(df):
    avg_vol = df.groupby(df.index.hour)["volume"].mean()
    return int(avg_vol.drop(0, errors="ignore").idxmax())


# ---------------------------------------------------------------------------
# Setup building — all ORB variants via cfg flags
# ---------------------------------------------------------------------------

def build_setups(df, cfg):
    """
    cfg keys (all optional except min_session_bars, min_rest_of_day):
        or_bars              int   default 1
        use_trailing_stop    bool  default False
        breakeven_trigger_r  float default 1.0
        require_entry_confirm bool default False
        partial_fraction     float default None  (enables partial-close recording)
        atr_series           Series default None
        atr_buffer_mult      float default 0.0
        trend_series         Series default None  (adds 'trend' column to output)
    """
    or_bars_n     = cfg.get("or_bars", 1)
    min_sb        = cfg["min_session_bars"]
    min_rod       = cfg["min_rest_of_day"]
    use_trailing  = cfg.get("use_trailing_stop", False)
    be_r          = cfg.get("breakeven_trigger_r", 1.0)
    trail_peak    = cfg.get("trail_peak", False)   # True = trail at peak-N*R after trigger
    trail_r       = cfg.get("trail_r", 1.0)        # R-multiple behind peak
    req_confirm   = cfg.get("require_entry_confirm", False)
    partial_frac  = cfg.get("partial_fraction", None)
    atr_series    = cfg.get("atr_series", None)
    atr_buf_mult  = cfg.get("atr_buffer_mult", 0.0)
    trend_series  = cfg.get("trend_series", None)
    wick_thresh      = cfg.get("wick_filter_threshold", None)  # skip if adverse wick / range > thresh
    wick_reverse     = cfg.get("wick_reverse", False)          # flip side instead of skipping
    entry_at_or_close = cfg.get("entry_at_or_close", False)   # enter at OR bar close vs next bar open
    stop_at_or_mid    = cfg.get("stop_at_or_mid", False)      # stop at OR midpoint instead of OR low/high
    stop_fraction     = cfg.get("stop_fraction", None)        # stop at or_low + frac*or_range (0=low, 0.5=mid, 1=high)
    trail_r_tight     = cfg.get("trail_r_tight", None)        # tighter trail R once profit >= trail_switch_r
    trail_switch_r    = cfg.get("trail_switch_r", 3.0)        # R level at which trail tightens
    min_trail_gap     = cfg.get("min_trail_gap", 0.0)         # min price gap for tight trail; fallback to trail_r if gap too small
    # option 4: step trail — list of (profit_r_threshold, trail_r) sorted ascending
    trail_steps       = cfg.get("trail_steps", None)          # e.g. [(2.0, 0.5), (4.0, 0.25)]
    # option 5: time-based exit — exit if no new peak for N bars after trail triggered
    no_peak_exit_bars = cfg.get("no_peak_exit_bars", None)    # int: bars without new peak before exit
    # option 3: ATR-based trail — trail at trail_atr_mult * ATR(period) behind peak
    trail_atr_mult    = cfg.get("trail_atr_mult", None)       # e.g. 1.5; replaces trail_r * stop_dist when set
    trail_atr_period  = cfg.get("trail_atr_period", 14)       # rolling ATR period (bars)
    # ratchet lock: list of (profit_r_trigger, lock_r) — move stop to entry + lock_r*stop_dist at each threshold
    ratchet_levels    = cfg.get("ratchet_levels", None)       # e.g. [(2.0, 1.0), (3.0, 2.0), (4.0, 3.0)]
    # OR range filter — skip setups outside this band
    min_or_range      = cfg.get("min_or_range", None)
    max_or_range      = cfg.get("max_or_range", None)
    # OR body ratio filter — skip doji OR bars (body/range < threshold)
    min_or_body_ratio = cfg.get("min_or_body_ratio", None)
    # close-breakout entry: wait for a bar to close through OR high/low, enter next bar open
    close_breakout              = cfg.get("close_breakout", False)
    breakout_window             = cfg.get("breakout_window", 6)      # max bars to watch after OR
    close_break_or_stop         = cfg.get("close_break_or_stop", False)     # use OR low/high as stop instead of breakout bar
    close_break_stop_fraction   = cfg.get("close_break_stop_fraction", None)  # fractional stop within OR: 0=OR edge, 0.5=OR mid
    min_breakout_body_ratio     = cfg.get("min_breakout_body_ratio", None)  # skip if breakout bar body/range < threshold
    min_breakout_margin         = cfg.get("min_breakout_margin", None)      # close must be >= N pts beyond OR level
    require_breakout_bar_dir    = cfg.get("require_breakout_bar_direction", False)  # breakout bar must close bullish(LONG)/bearish(SHORT)
    # pullback/retest entry: wait for price to break OR then retrace back to OR level
    pullback_entry          = cfg.get("pullback_entry", False)
    pullback_window         = cfg.get("pullback_window", 12)      # max bars to wait for retest after breakout
    pullback_tolerance      = cfg.get("pullback_tolerance", 0)    # pts beyond OR level still counts as retest
    min_breakout_excursion  = cfg.get("min_breakout_excursion", 0) # min pts beyond OR before watching for pullback
    pullback_stop_fraction  = cfg.get("pullback_stop_fraction", None)  # stop = OR_low + frac*OR_range (None = OR edge)
    fixed_target_r          = cfg.get("fixed_target_r", None)         # exit at fixed R multiple instead of trailing
    vol_stop_atr_mult       = cfg.get("vol_stop_atr_mult", None)      # stop = entry ± N*daily_ATR instead of OR edge
    fixed_stop_pts          = cfg.get("fixed_stop_pts", None)         # stop = entry ± N points (fixed, no OR anchor)
    vol_filter_threshold    = cfg.get("vol_filter_threshold", None)   # skip if OR bar vol > N × rolling median
    vol_filter_window       = cfg.get("vol_filter_window", 20)        # rolling window (days) for median (shift=1, no look-ahead)
    min_stop_pct            = cfg.get("min_stop_pct", 0.0)            # skip stops < entry * min_stop_pct (matches live_monitor MIN_STOP_PCT)

    df = df.copy()
    df["_hour"] = df.index.hour
    df["_date"] = df.index.date

    # volume filter: rolling median of OR bar volume (shift=1 = no look-ahead)
    if vol_filter_threshold is not None:
        _or_vol = df[df.index.hour == 14]["volume"].groupby(df[df.index.hour == 14].index.date).first()
        _or_vol.index = pd.to_datetime(_or_vol.index)
        _vol_median = _or_vol.rolling(vol_filter_window).median().shift(1)
        _vol_ratio  = (_or_vol / _vol_median).to_dict()  # Timestamp(date) -> ratio
    else:
        _vol_ratio = {}

    if trail_atr_mult is not None:
        tr = pd.concat([
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"]  - df["close"].shift()).abs(),
        ], axis=1).max(axis=1)
        df["_atr"] = tr.rolling(trail_atr_period).mean()
    else:
        df["_atr"] = np.nan
    session_open_hour = detect_session_hour(df)
    print(f"Detected session open hour: {session_open_hour}:00")

    records = []
    rejected = 0
    wick_reversed = 0

    for day, day_df in df.groupby("_date"):
        day_df = day_df.sort_index()
        session = day_df[day_df["_hour"] >= session_open_hour]
        min_bars_needed = min_sb + (1 if req_confirm else 0)
        if len(session) < min_bars_needed:
            continue

        or_bars = session.iloc[:or_bars_n]
        or_open  = or_bars["open"].iloc[0]
        or_close = or_bars["close"].iloc[-1]
        or_high  = or_bars["high"].max()
        or_low   = or_bars["low"].min()
        or_range = or_high - or_low
        if or_range == 0 or pd.isna(or_range):
            continue
        if min_or_range is not None and or_range < min_or_range:
            continue
        if max_or_range is not None and or_range > max_or_range:
            continue
        if min_or_body_ratio is not None:
            or_body = abs(or_bars["close"].iloc[-1] - or_bars["open"].iloc[0])
            if or_range > 0 and or_body / or_range < min_or_body_ratio:
                continue

        day_ts = pd.Timestamp(day)
        # volume filter: skip if OR bar volume > threshold × rolling median
        if vol_filter_threshold is not None:
            _ratio = _vol_ratio.get(day_ts, np.nan)
            if pd.isna(_ratio) or _ratio >= vol_filter_threshold:
                rejected += 1
                continue

        atr_val = atr_series.get(day_ts, np.nan) if atr_series is not None else np.nan
        buffer  = atr_buf_mult * atr_val if not pd.isna(atr_val) else 0.0
        if atr_buf_mult > 0 and pd.isna(atr_val):
            continue

        or_mid = (or_high + or_low) / 2
        if or_close > or_open:
            side = 1
            if stop_fraction is not None:
                raw_stop = or_low + stop_fraction * or_range
            elif stop_at_or_mid:
                raw_stop = or_mid
            else:
                raw_stop = or_low
            initial_stop = raw_stop - buffer
        elif or_close < or_open:
            side = -1
            if stop_fraction is not None:
                raw_stop = or_high - stop_fraction * or_range
            elif stop_at_or_mid:
                raw_stop = or_mid
            else:
                raw_stop = or_high
            initial_stop = raw_stop + buffer
        else:
            continue

        if wick_thresh is not None and or_range > 0:
            # adverse wick: upper wick for longs, lower wick for shorts
            adverse_wick = (or_high - or_close) if side == 1 else (or_close - or_low)
            if adverse_wick / or_range > wick_thresh:
                if wick_reverse:
                    side = -side
                    # stop is now on the opposite side — flip it too
                    initial_stop = or_low - buffer if side == 1 else or_high + buffer
                    wick_reversed += 1
                else:
                    rejected += 1
                    continue

        rest = session.iloc[or_bars_n:]
        if len(rest) < min_rod + (1 if req_confirm else 0):
            continue

        if close_breakout:
            # watch up to breakout_window bars for a close outside the OR range
            watch = rest.iloc[:breakout_window]
            breakout_bar = None
            breakout_side = None
            for _, wbar in watch.iterrows():
                if wbar["close"] > or_high:
                    breakout_bar = wbar
                    breakout_side = 1
                    break
                elif wbar["close"] < or_low:
                    breakout_bar = wbar
                    breakout_side = -1
                    break
            if breakout_bar is None:
                rejected += 1
                continue
            # optional filters on the breakout bar itself
            brk_range = breakout_bar["high"] - breakout_bar["low"]
            if min_breakout_body_ratio is not None and brk_range > 0:
                brk_body = abs(breakout_bar["close"] - breakout_bar["open"])
                if brk_body / brk_range < min_breakout_body_ratio:
                    rejected += 1
                    continue
            if min_breakout_margin is not None:
                margin = (breakout_bar["close"] - or_high) if breakout_side == 1 else (or_low - breakout_bar["close"])
                if margin < min_breakout_margin:
                    rejected += 1
                    continue
            if require_breakout_bar_dir:
                if breakout_side == 1 and breakout_bar["close"] <= breakout_bar["open"]:
                    rejected += 1
                    continue
                if breakout_side == -1 and breakout_bar["close"] >= breakout_bar["open"]:
                    rejected += 1
                    continue
            # entry bar = bar after the breakout bar
            breakout_idx = rest.index.get_loc(breakout_bar.name)
            if breakout_idx + 1 >= len(rest):
                rejected += 1
                continue
            side         = breakout_side
            entry_bar    = rest.iloc[breakout_idx + 1]
            outcome_bars = rest.iloc[breakout_idx + 2:]
            # stop placement
            if close_break_or_stop:
                if close_break_stop_fraction is not None:
                    # fractional: 0 = OR edge, 0.5 = OR mid, 1.0 = opposite OR edge
                    initial_stop = (or_low + close_break_stop_fraction * or_range) if side == 1 \
                                   else (or_high - close_break_stop_fraction * or_range)
                else:
                    initial_stop = or_low if side == 1 else or_high
            else:
                initial_stop = breakout_bar["low"] if side == 1 else breakout_bar["high"]
        elif req_confirm:
            candidate = rest.iloc[0]
            ok = (side == 1 and candidate["close"] > candidate["open"]) or \
                 (side == -1 and candidate["close"] < candidate["open"])
            if not ok:
                rejected += 1
                continue
            entry_bar    = rest.iloc[1]
            outcome_bars = rest.iloc[2:]
        elif pullback_entry:
            # Phase 1: find breakout bar (any bar whose high/low exceeds OR)
            breakout_idx = None
            for i, (_, b) in enumerate(rest.iterrows()):
                if side == 1 and b["high"] > or_high + min_breakout_excursion:
                    breakout_idx = i; break
                elif side == -1 and b["low"] < or_low - min_breakout_excursion:
                    breakout_idx = i; break
            if breakout_idx is None:
                rejected += 1; continue
            # Phase 2: find retest bar — price comes back to OR level within pullback_window bars
            # Must be a SEPARATE bar from breakout bar (i.e. start from breakout_idx + 1)
            # AND the breakout bar itself must not already be a retest (require meaningful excursion)
            brk_bar = rest.iloc[breakout_idx]
            if side == 1:
                excursion = brk_bar["high"] - or_high
            else:
                excursion = or_low - brk_bar["low"]
            if excursion < min_breakout_excursion:
                rejected += 1; continue
            retest_bar = None
            retest_idx = None
            watch_end  = min(breakout_idx + 1 + pullback_window, len(rest))
            for i in range(breakout_idx + 1, watch_end):
                b = rest.iloc[i]
                if side == 1 and b["low"] <= or_high + pullback_tolerance:
                    retest_bar = b; retest_idx = i; break
                elif side == -1 and b["high"] >= or_low - pullback_tolerance:
                    retest_bar = b; retest_idx = i; break
            if retest_bar is None:
                rejected += 1; continue
            # entry = limit at OR high/low (simulated as OR level, filled if retest bar touches it)
            entry_price_limit = or_high if side == 1 else or_low
            outcome_bars = rest.iloc[retest_idx + 1:]
            if len(outcome_bars) < 1:
                rejected += 1; continue
            if pullback_stop_fraction is not None:
                initial_stop = (or_low + pullback_stop_fraction * or_range) if side == 1 \
                               else (or_high - pullback_stop_fraction * or_range)
            else:
                initial_stop = or_low if side == 1 else or_high
            # use entry_price_limit as entry (limit fill at OR level)
            stop_dist = abs(entry_price_limit - initial_stop)
            if stop_dist == 0:
                rejected += 1; continue
            if side == 1 and initial_stop >= entry_price_limit:
                rejected += 1; continue
            if side == -1 and initial_stop <= entry_price_limit:
                rejected += 1; continue
            # fall through with entry/initial_stop/stop_dist/outcome_bars set
            entry    = entry_price_limit
            entry_bar = retest_bar
        else:
            entry_bar    = rest.iloc[0]
            outcome_bars = rest.iloc[1:]

        if not pullback_entry:
            entry = entry_bar["open"]
        # vol-scaled stop: override initial_stop with entry ± N*daily_ATR
        if vol_stop_atr_mult is not None and not pd.isna(atr_val):
            initial_stop = entry - side * vol_stop_atr_mult * atr_val
        # fixed-point stop: override initial_stop with entry ± N pts
        if fixed_stop_pts is not None:
            initial_stop = entry - side * fixed_stop_pts
        # guard: stop must be on the losing side of entry
        if side == 1 and initial_stop >= entry:
            rejected += 1
            continue
        if side == -1 and initial_stop <= entry:
            rejected += 1
            continue
        stop_dist = abs(entry - initial_stop)
        if stop_dist == 0:
            continue
        if min_stop_pct and stop_dist < entry * min_stop_pct:
            rejected += 1
            continue

        # ATR at entry bar for option 3 trail
        atr_at_entry = df.loc[entry_bar.name, "_atr"] if trail_atr_mult is not None else np.nan

        current_stop        = initial_stop
        breakeven_triggered = False
        peak_price          = entry   # tracks best price seen after trigger fires
        bars_since_peak     = 0       # for no_peak_exit_bars (option 5)
        exit_price = outcome_bars.iloc[-1]["close"] if len(outcome_bars) > 0 else entry_bar["close"]
        mae = 0.0  # worst adverse excursion in price units (≤ 0)
        mfe = 0.0  # best favorable excursion in price units (≥ 0)

        # check entry bar: stop can be hit on the same bar we enter
        stopped_on_entry_bar = False
        if side == 1 and entry_bar["low"] <= current_stop:
            exit_price = current_stop
            mae = min(mae, entry_bar["low"] - entry)
            stopped_on_entry_bar = True
        elif side == -1 and entry_bar["high"] >= current_stop:
            exit_price = current_stop
            mae = min(mae, entry - entry_bar["high"])
            stopped_on_entry_bar = True

        target_price = (entry + fixed_target_r * stop_dist * side) if fixed_target_r is not None else None

        for _, bar in outcome_bars.iterrows():
            if stopped_on_entry_bar:
                break
            # fixed target hit
            if target_price is not None:
                if side == 1 and bar["high"] >= target_price:
                    exit_price = target_price; break
                elif side == -1 and bar["low"] <= target_price:
                    exit_price = target_price; break
            if side == 1 and bar["low"] <= current_stop:
                exit_price = current_stop
                break
            elif side == -1 and bar["high"] >= current_stop:
                exit_price = current_stop
                break

            mae = min(mae, side * (bar["low"]  - entry) if side == 1 else side * (bar["high"] - entry))
            mfe = max(mfe, side * (bar["high"] - entry) if side == 1 else side * (bar["low"]  - entry))

            if (use_trailing or partial_frac is not None):
                if not breakeven_triggered:
                    if side == 1 and bar["high"] >= entry + be_r * stop_dist:
                        breakeven_triggered = True
                        peak_price = bar["high"]
                    elif side == -1 and bar["low"] <= entry - be_r * stop_dist:
                        breakeven_triggered = True
                        peak_price = bar["low"]

                if breakeven_triggered:
                    if trail_peak:
                        profit_r    = side * (peak_price - entry) / stop_dist
                        # option 3: ATR-based trail distance
                        if trail_atr_mult is not None and not np.isnan(atr_at_entry):
                            trail_dist = trail_atr_mult * atr_at_entry
                        else:
                            # option 4: step trail — pick trail_r from steps table
                            if trail_steps:
                                eff_trail_r = trail_r
                                for thresh, r in sorted(trail_steps):
                                    if profit_r >= thresh:
                                        eff_trail_r = r
                            else:
                                use_tight   = (trail_r_tight is not None and profit_r >= trail_switch_r
                                               and trail_r_tight * stop_dist >= min_trail_gap)
                                eff_trail_r = trail_r_tight if use_tight else trail_r
                            trail_dist = eff_trail_r * stop_dist

                        prev_peak = peak_price
                        if side == 1:
                            peak_price   = max(peak_price, bar["high"])
                            current_stop = max(current_stop, peak_price - trail_dist)
                        else:
                            peak_price   = min(peak_price, bar["low"])
                            current_stop = min(current_stop, peak_price + trail_dist)

                        # ratchet: lock stop to entry + lock_r * stop_dist at profit thresholds
                        if ratchet_levels:
                            cur_profit_r = side * (bar["high"] - entry) / stop_dist if side == 1 else side * (bar["low"] - entry) / stop_dist
                            for thresh, lock_r in sorted(ratchet_levels):
                                if cur_profit_r >= thresh:
                                    locked = entry + side * lock_r * stop_dist
                                    current_stop = max(current_stop, locked) if side == 1 else min(current_stop, locked)

                        # option 5: time-based exit — exit if no new peak for N bars
                        if no_peak_exit_bars is not None:
                            if peak_price == prev_peak:
                                bars_since_peak += 1
                            else:
                                bars_since_peak = 0
                            if bars_since_peak >= no_peak_exit_bars:
                                exit_price = bar["close"]
                                break
                    else:
                        # original behaviour: lock at breakeven
                        current_stop = entry

        rec = {
            "date": day, "side": side, "entry": entry, "stop_dist": stop_dist,
            "or_range": or_range, "weekday": day_ts.weekday(),
            "exit_price": exit_price, "breakeven_triggered": breakeven_triggered,
            "mae_r": mae / stop_dist, "mfe_r": mfe / stop_dist,
        }
        if partial_frac is not None:
            rec["r_target_price"] = entry + side * be_r * stop_dist
        if trend_series is not None:
            rec["trend"] = trend_series.get(day_ts, np.nan)

        records.append(rec)

    if req_confirm:
        print(f"Rejected {rejected} days where entry bar contradicted OR direction")
    if wick_thresh is not None:
        print(f"Wick filter (thresh={wick_thresh}): {wick_reversed} reversed, {rejected} skipped, {len(records)} taken")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Equity curves
# ---------------------------------------------------------------------------

def run_equity_curve(setups, spread_cost, risk=0.01, max_lev=4, aum0=25000):
    aum = aum0
    curve, trades = [], []
    for _, row in setups.iterrows():
        shares = np.floor(min(aum * risk / row["stop_dist"], max_lev * aum / row["entry"]))
        if shares > 0:
            pnl = row["side"] * (row["exit_price"] - row["entry"]) * shares - shares * spread_cost
            aum += pnl
            trades.append({"date": row["date"], "side": row["side"], "pnl": pnl})
        curve.append({"date": row["date"], "aum": aum})
    return pd.DataFrame(curve), pd.DataFrame(trades)


def run_equity_curve_partial(setups, spread_cost, partial_fraction=0.5, risk=0.01, max_lev=4, aum0=25000):
    aum = aum0
    curve, trades = [], []
    for _, row in setups.iterrows():
        total = np.floor(min(aum * risk / row["stop_dist"], max_lev * aum / row["entry"]))
        if total <= 0:
            curve.append({"date": row["date"], "aum": aum})
            continue
        if row["breakeven_triggered"]:
            a = np.floor(total * partial_fraction)
            b = total - a
            pnl = (row["side"] * (row["r_target_price"] - row["entry"]) * a - a * spread_cost +
                   row["side"] * (row["exit_price"] - row["entry"]) * b - b * spread_cost)
        else:
            pnl = row["side"] * (row["exit_price"] - row["entry"]) * total - total * spread_cost
        aum += pnl
        trades.append({"date": row["date"], "side": row["side"], "pnl": pnl})
        curve.append({"date": row["date"], "aum": aum})
    return pd.DataFrame(curve), pd.DataFrame(trades)


def run_equity_curve_variable_risk(setups, spread_cost, risk_aligned=0.01, risk_counter=0.005, max_lev=4, aum0=25000):
    aum = aum0
    curve, trades = [], []
    base_risk = max(risk_aligned, risk_counter)
    for _, row in setups.iterrows():
        aligned = row["side"] == row["trend"]
        risk = risk_aligned if aligned else risk_counter
        shares = np.floor(min(aum * risk / row["stop_dist"], max_lev * aum / row["entry"]))
        if shares > 0:
            pnl = row["side"] * (row["exit_price"] - row["entry"]) * shares - shares * spread_cost
            aum += pnl
            trades.append({"date": row["date"], "side": row["side"], "pnl": pnl, "aligned": aligned})
        curve.append({"date": row["date"], "aum": aum})
    return pd.DataFrame(curve), pd.DataFrame(trades)


# ---------------------------------------------------------------------------
# Stats helpers
# ---------------------------------------------------------------------------

def max_consecutive(trades_df, win=False):
    if len(trades_df) == 0:
        return 0
    flags = trades_df["pnl"].values > 0 if win else trades_df["pnl"].values <= 0
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def summary_stats(curve_df, aum0=25000):
    if len(curve_df) == 0:
        return {}
    total_ret = curve_df["aum"].iloc[-1] / aum0 - 1
    num_years = len(curve_df) / 252
    cagr   = (1 + total_ret) ** (1 / num_years) - 1 if num_years > 0 and (1 + total_ret) > 0 else float("nan")
    dr     = curve_df["aum"].pct_change().dropna()
    sharpe = (dr.mean() / dr.std()) * np.sqrt(252) if dr.std() > 0 else float("nan")
    nav    = curve_df["aum"].values
    dd     = (nav - np.maximum.accumulate(nav)) / np.maximum.accumulate(nav)
    return {"final": curve_df["aum"].iloc[-1], "return": total_ret, "cagr": cagr, "sharpe": sharpe, "maxdd": dd.min()}


def _run_random_baseline(df, setups, n_trades, spread_cost, lookout_bars,
                         n_simulations=200, risk=0.01, max_lev=4, aum0=25000):
    rng = np.random.default_rng(99)
    sl_pcts = (setups["stop_dist"] / setups["entry"]).values
    closes, highs, lows = df["close"].values, df["high"].values, df["low"].values
    n = len(df)
    finals = []
    for _ in range(n_simulations):
        aum = aum0
        for bar_i, side, sl_pct in zip(
            rng.integers(50, n - lookout_bars - 5, size=n_trades),
            rng.choice([1, -1], size=n_trades),
            rng.choice(sl_pcts, size=n_trades),
        ):
            entry  = closes[bar_i]
            sl_dist = entry * sl_pct
            stop   = entry - side * sl_dist
            shares = np.floor(min(aum * risk / sl_dist, max_lev * aum / entry))
            if shares <= 0:
                continue
            exit_p = closes[min(bar_i + lookout_bars, n - 1)]
            for j in range(bar_i + 1, min(bar_i + lookout_bars, n)):
                if side == 1 and lows[j] <= stop:
                    exit_p = stop; break
                elif side == -1 and highs[j] >= stop:
                    exit_p = stop; break
            aum += side * (exit_p - entry) * shares - shares * spread_cost
        finals.append(aum)
    return np.array(finals)


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze(setups, df, spread_cost, label, cfg=None, equity_fn=None):
    cfg = cfg or {}
    aum0         = cfg.get("aum_0", 25000)
    n_folds      = cfg.get("n_folds", 5)
    lookout_bars = cfg.get("lookout_bars", 40)

    if equity_fn is None:
        equity_fn = lambda s, sc, aum0=aum0: run_equity_curve(
            s, sc, risk=cfg.get("risk", 0.01), max_lev=cfg.get("max_lev", 4), aum0=aum0
        )

    print(f"\n--- {label} ---")
    print(f"Setups: {len(setups)}")
    if len(setups) == 0:
        print("No setups.")
        return

    curve, trades = equity_fn(setups, spread_cost)
    stats = summary_stats(curve, aum0)
    print(f"Full-period: Final=${stats['final']:,.2f}  CAGR={stats['cagr']*100:.2f}%  "
          f"Sharpe={stats['sharpe']:.3f}  MaxDD={stats['maxdd']*100:.2f}%  Trades={len(trades)}")
    slip_pts = cfg.get("slippage_stress_pts", 5.0)
    if slip_pts and slip_pts > 0:
        s_curve, _ = equity_fn(setups, spread_cost + slip_pts)
        s_stats = summary_stats(s_curve, aum0)
        print(f"Slippage stress (+{slip_pts:.1f}pts): Final=${s_stats['final']:,.2f}  CAGR={s_stats['cagr']*100:.2f}%  "
              f"Sharpe={s_stats['sharpe']:.3f}  MaxDD={s_stats['maxdd']*100:.2f}%")

    fragile_at = None
    if len(trades) > 0:
        wr = (trades["pnl"] > 0).mean()
        print(f"Win rate: {wr:.2%}  Max consec losses: {max_consecutive(trades)}  "
              f"Max consec wins: {max_consecutive(trades, win=True)}")
        print(f"Worst: ${trades['pnl'].min():,.2f}   Best: ${trades['pnl'].max():,.2f}")
        total_pnl = trades["pnl"].sum()
        if total_pnl != 0:
            sorted_pnl = trades["pnl"].sort_values(ascending=False)
            for n in [10, 20, 50, 100]:
                if n >= len(trades):
                    continue
                top = sorted_pnl.head(n).sum()
                remainder = total_pnl - top
                print(f"Top {n} of {len(trades)} trades: {top/total_pnl*100:.1f}% of profit")
                if fragile_at is None and remainder <= 0:
                    fragile_at = n
            if fragile_at is not None:
                print(f"WARNING — Fragile: profitability depends on top {fragile_at} trades (would flip negative without them).")
            else:
                print("Concentration check passed.")

    if "breakeven_triggered" in setups.columns:
        nt = setups["breakeven_triggered"].sum()
        print(f"Breakeven triggered: {nt}/{len(setups)} ({nt/len(setups)*100:.1f}%)")

    fold_size = len(setups) // n_folds
    aum_wf = aum0
    wf_curve = []
    wf_stats = {}
    rf = np.array([])
    for fold in range(1, n_folds):
        ts = fold * fold_size
        te = (fold + 1) * fold_size if fold < n_folds - 1 else len(setups)
        fc, _ = equity_fn(setups.iloc[ts:te], spread_cost, aum0=aum_wf)
        if len(fc) > 0:
            aum_wf = fc["aum"].iloc[-1]
            wf_curve.append(fc)
    if wf_curve:
        wf_stats = summary_stats(pd.concat(wf_curve, ignore_index=True), aum0)
        print(f"Walk-forward OOS: Final=${wf_stats['final']:,.2f}  CAGR={wf_stats['cagr']*100:.2f}%  "
              f"Sharpe={wf_stats['sharpe']:.3f}  MaxDD={wf_stats['maxdd']*100:.2f}%")
        rf = _run_random_baseline(df, setups, len(trades), spread_cost, lookout_bars,
                                  risk=cfg.get("risk", 0.01), aum0=aum0)
        print(f"Random baseline: mean=${rf.mean():,.2f}  Beat {(rf < wf_stats['final']).mean()*100:.1f}% of sims")

    return {
        "label": label,
        "trades": len(trades),
        "final_aum": stats["final"],
        "cagr": stats["cagr"],
        "sharpe": stats["sharpe"],
        "maxdd": stats["maxdd"],
        "wf_final_aum": wf_stats.get("final"),
        "wf_cagr": wf_stats.get("cagr"),
        "random_pct_beaten": float((rf < wf_stats["final"]).mean()) if len(rf) and wf_stats else None,
        "concentration_fragile_at": fragile_at,
    }


# ---------------------------------------------------------------------------
# Experiment journal
# ---------------------------------------------------------------------------

def log_experiment(result, idea_type, notes="", path="journal.csv"):
    """
    Append one row to journal.csv for a completed backtest run.

    idea_type: "new_idea" | "param_variant" | "feature_add"

    Call this explicitly after analyze() for runs worth recording.
    analyze() does NOT call it automatically.
    """
    def _fmt(v, scale=1, decimals=2):
        return round(v * scale, decimals) if v is not None else ""

    row = {
        "timestamp":          datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%S"),
        "label":              result["label"],
        "idea_type":          idea_type,
        "trades":             result["trades"],
        "final_aum":          _fmt(result["final_aum"]),
        "cagr_pct":           _fmt(result["cagr"], 100),
        "sharpe":             _fmt(result["sharpe"], 1, 3),
        "maxdd_pct":          _fmt(result["maxdd"], 100),
        "wf_cagr_pct":        _fmt(result.get("wf_cagr"), 100),
        "random_pct_beaten":  _fmt(result.get("random_pct_beaten"), 100, 1),
        "fragile_at":         result.get("concentration_fragile_at") or "",
        "notes":              notes,
    }
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=row.keys())
        if is_new:
            w.writeheader()
        w.writerow(row)
