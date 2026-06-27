"""
Deep audit of CLOSEBREAK-VOLFILT-M30.
1. Year-by-year breakdown with monthly drill-down
2. Sanity checks: lookahead, stop placement, entry bar fills
3. Concrete trade log for June 2026 (or most recent month with trades)
"""
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, detect_session_hour
from orb.configs import CLOSEBREAK_VOLFILT_M30

# ── reproduce build_setups manually so we can inspect every step ──────────────

def build_verbose(df, cfg):
    or_bars_n  = cfg.get("or_bars", 1)
    min_sb     = cfg["min_session_bars"]
    min_rod    = cfg["min_rest_of_day"]
    be_r       = cfg.get("breakeven_trigger_r", 1.0)
    trail_r    = cfg.get("trail_r", 1.0)
    trail_r_tight  = cfg.get("trail_r_tight", None)
    trail_switch_r = cfg.get("trail_switch_r", 3.0)
    min_or_body_ratio  = cfg.get("min_or_body_ratio", None)
    breakout_window    = cfg.get("breakout_window", 6)
    close_break_stop_fraction = cfg.get("close_break_stop_fraction", None)
    vol_filter_threshold = cfg.get("vol_filter_threshold", None)
    vol_filter_window    = cfg.get("vol_filter_window", 20)

    df = df.copy()
    df["_hour"] = df.index.hour
    df["_date"] = df.index.date

    # vol filter: rolling median — shift(1) = use only PRIOR days
    _or_vol = df[df.index.hour == 14]["volume"].groupby(df[df.index.hour == 14].index.date).first()
    _or_vol.index = pd.to_datetime(_or_vol.index)
    _vol_median = _or_vol.rolling(vol_filter_window).median().shift(1)
    _vol_ratio  = (_or_vol / _vol_median).to_dict()

    session_open_hour = detect_session_hour(df)

    records = []
    skips = []

    for day, day_df in df.groupby("_date"):
        day_df  = day_df.sort_index()
        session = day_df[day_df["_hour"] >= session_open_hour]
        if len(session) < min_sb:
            skips.append((day, "too_few_bars", None, None, None))
            continue

        or_bars  = session.iloc[:or_bars_n]
        or_open  = or_bars["open"].iloc[0]
        or_close = or_bars["close"].iloc[-1]
        or_high  = or_bars["high"].max()
        or_low   = or_bars["low"].min()
        or_range = or_high - or_low
        if or_range == 0:
            skips.append((day, "zero_range", None, None, None))
            continue

        # body ratio filter
        if min_or_body_ratio is not None:
            or_body = abs(or_close - or_open)
            if or_body / or_range < min_or_body_ratio:
                skips.append((day, "doji", round(or_body/or_range, 3), None, None))
                continue

        # vol filter
        day_ts = pd.Timestamp(day)
        or_vol   = _or_vol.get(day_ts, np.nan)
        med      = _vol_median.get(day_ts, np.nan)
        ratio    = _vol_ratio.get(day_ts, np.nan)
        if pd.isna(ratio) or ratio >= vol_filter_threshold:
            skips.append((day, "vol_filter", round(ratio, 2) if not pd.isna(ratio) else 'nan', round(or_vol) if not pd.isna(or_vol) else 'nan', round(med) if not pd.isna(med) else 'nan'))
            continue

        # direction from OR bar
        if or_close > or_open:
            side = 1
        elif or_close < or_open:
            side = -1
        else:
            skips.append((day, "doji_flat", None, None, None))
            continue

        # watch for close-breakout
        rest  = session.iloc[or_bars_n:]
        watch = rest.iloc[:breakout_window]
        breakout_bar  = None
        breakout_side = None
        for _, wbar in watch.iterrows():
            if wbar["close"] > or_high:
                breakout_bar = wbar; breakout_side = 1; break
            elif wbar["close"] < or_low:
                breakout_bar = wbar; breakout_side = -1; break

        if breakout_bar is None:
            skips.append((day, "no_breakout", None, None, None))
            continue

        # entry bar = bar AFTER breakout bar
        breakout_idx = rest.index.get_loc(breakout_bar.name)
        if breakout_idx + 1 >= len(rest):
            skips.append((day, "no_entry_bar", None, None, None))
            continue

        side         = breakout_side
        entry_bar    = rest.iloc[breakout_idx + 1]
        outcome_bars = rest.iloc[breakout_idx + 2:]

        # stop: OR + 35% fractional
        if side == 1:
            initial_stop = or_low + close_break_stop_fraction * or_range
        else:
            initial_stop = or_high - close_break_stop_fraction * or_range

        entry    = entry_bar["open"]
        stop_dist = abs(entry - initial_stop)
        if stop_dist == 0 or (side == 1 and initial_stop >= entry) or (side == -1 and initial_stop <= entry):
            skips.append((day, "bad_stop", None, None, None))
            continue

        # simulate trade
        current_stop = initial_stop
        be_triggered = False
        peak_price   = entry
        exit_price   = outcome_bars.iloc[-1]["close"] if len(outcome_bars) > 0 else entry_bar["close"]

        # check entry bar stop
        stopped_on_entry = False
        if side == 1 and entry_bar["low"] <= current_stop:
            exit_price = current_stop; stopped_on_entry = True
        elif side == -1 and entry_bar["high"] >= current_stop:
            exit_price = current_stop; stopped_on_entry = True

        for _, bar in outcome_bars.iterrows():
            if stopped_on_entry:
                break
            if side == 1 and bar["low"] <= current_stop:
                exit_price = current_stop; break
            elif side == -1 and bar["high"] >= current_stop:
                exit_price = current_stop; break

            if not be_triggered:
                if side == 1 and bar["high"] >= entry + be_r * stop_dist:
                    be_triggered = True; peak_price = bar["high"]
                elif side == -1 and bar["low"] <= entry - be_r * stop_dist:
                    be_triggered = True; peak_price = bar["low"]

            if be_triggered:
                profit_r = side * (peak_price - entry) / stop_dist
                use_tight = trail_r_tight is not None and profit_r >= trail_switch_r
                eff_trail_r = trail_r_tight if use_tight else trail_r
                trail_dist  = eff_trail_r * stop_dist
                if side == 1:
                    peak_price   = max(peak_price, bar["high"])
                    current_stop = max(current_stop, peak_price - trail_dist)
                else:
                    peak_price   = min(peak_price, bar["low"])
                    current_stop = min(current_stop, peak_price + trail_dist)

        outcome_r = side * (exit_price - entry) / stop_dist

        records.append({
            "date":         day,
            "side":         "LONG" if side == 1 else "SHORT",
            "or_open":      round(or_open, 1),
            "or_close":     round(or_close, 1),
            "or_high":      round(or_high, 1),
            "or_low":       round(or_low, 1),
            "or_range":     round(or_range, 1),
            "or_body_ratio":round(abs(or_close-or_open)/or_range, 3),
            "vol_ratio":    round(ratio, 2),
            "breakout_bar_time": breakout_bar.name,
            "breakout_close":    round(breakout_bar["close"], 1),
            "entry_bar_time":    entry_bar.name,
            "entry":        round(entry, 1),
            "stop":         round(initial_stop, 1),
            "stop_dist":    round(stop_dist, 1),
            "exit":         round(exit_price, 1),
            "outcome_r":    round(outcome_r, 3),
            "be_triggered": be_triggered,
        })

    return pd.DataFrame(records), skips

# ─────────────────────────────────────────────────────────────────────────────

cfg = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

trades, skips = build_verbose(df, cfg)
trades['year']  = trades['date'].apply(lambda d: d.year)
trades['month'] = trades['date'].apply(lambda d: d.month)

# ── 1. SANITY CHECKS ────────────────────────────────────────────────────────
print("\n=== SANITY CHECKS ===")

# Check 1: stop always on losing side of entry
bad_stop = trades[(trades['side']=='LONG')  & (trades['stop'] >= trades['entry'])]
bad_stop = pd.concat([bad_stop, trades[(trades['side']=='SHORT') & (trades['stop'] <= trades['entry'])]])
print(f"[{'PASS' if len(bad_stop)==0 else 'FAIL'}] Stop on losing side of entry: {len(bad_stop)} violations")

# Check 2: entry is always a bar open (not OR bar itself)
# entry_bar_time must be AFTER breakout_bar_time
bad_entry_timing = trades[trades['entry_bar_time'] <= trades['breakout_bar_time']]
print(f"[{'PASS' if len(bad_entry_timing)==0 else 'FAIL'}] Entry bar strictly after breakout bar: {len(bad_entry_timing)} violations")

# Check 3: breakout bar time must be >= 14:30 (i.e. at least 1 bar after 14:00 OR)
early_brk = trades[trades['breakout_bar_time'].dt.hour < 14]
print(f"[{'PASS' if len(early_brk)==0 else 'FAIL'}] Breakout bar after OR close: {len(early_brk)} violations")

# Check 4: vol filter uses shift(1) — no same-day vol used
# we can't directly test this, but verify: for days that passed, ratio < threshold
above = trades[trades['vol_ratio'] >= CLOSEBREAK_VOLFILT_M30['vol_filter_threshold']]
print(f"[{'PASS' if len(above)==0 else 'FAIL'}] All passing vol ratios below threshold ({CLOSEBREAK_VOLFILT_M30['vol_filter_threshold']}x): {len(above)} violations")

# Check 5: stop is inside OR range (not at OR edge for longs when or_low+frac > entry)
# just flag if outcome_r is exactly +/-1.0 (could mean stop == entry, i.e. we entered into a bad stop)
weird_r = trades[(trades['outcome_r'].abs() < 0.01)]
print(f"[INFO] Trades with |outcome_r| < 0.01 (potential bad fill): {len(weird_r)}")

# Check 6: outcome_r < 0 with be_triggered=True means ... unusual (trail stopped below breakeven)
impossible = trades[(trades['be_triggered']==True) & (trades['outcome_r'] < 0)]
print(f"[INFO] Trades where BE triggered but outcome_r < 0 (stop below breakeven): {len(impossible)}")
if len(impossible):
    print("  → These are valid: be_triggered means peak hit +1R, trail can pull stop below +0R if price reverses quickly.")

print()

# ── 2. YEAR-BY-YEAR + MONTHLY ─────────────────────────────────────────────
print("=== YEAR-BY-YEAR BREAKDOWN ===")
print(f"  {'Year':<6}  {'N':>4}  {'Win%':>6}  {'Exp R':>8}  {'MaxW':>8}  {'MaxL':>8}  {'MCL':>4}  {'WinR sum':>9}")
print("  " + "-"*65)
for yr, g in trades.groupby('year'):
    wins = (g['outcome_r'] > 0).sum()
    mcl = 0; cur = 0
    for v in g['outcome_r']:
        cur = cur+1 if v < 0 else 0
        mcl = max(mcl, cur)
    print(f"  {yr:<6}  {len(g):>4}  {100*wins/len(g):>5.1f}%  {g['outcome_r'].mean():>+8.3f}  "
          f"{g['outcome_r'].max():>+8.3f}  {g['outcome_r'].min():>+8.3f}  {mcl:>4}  {g['outcome_r'].sum():>+9.2f}R")

print()
print("=== MONTHLY BREAKDOWN (all years) ===")
print(f"  {'Month':<12}  {'N':>4}  {'Win%':>6}  {'Exp R':>8}  {'Tot R':>8}")
print("  " + "-"*50)
for (yr, mo), g in trades.groupby(['year','month']):
    mname = pd.Timestamp(f'{yr}-{mo:02d}-01').strftime('%Y-%b')
    wins  = (g['outcome_r'] > 0).sum()
    print(f"  {mname:<12}  {len(g):>4}  {100*wins/len(g):>5.1f}%  {g['outcome_r'].mean():>+8.3f}  {g['outcome_r'].sum():>+8.2f}R")

print()

# ── 3. SIDE BREAKDOWN ────────────────────────────────────────────────────────
print("=== LONG vs SHORT ===")
for side, g in trades.groupby('side'):
    wins = (g['outcome_r'] > 0).sum()
    print(f"  {side:<6}: N={len(g):>3}, Win={100*wins/len(g):.1f}%, Exp={g['outcome_r'].mean():+.3f}R, Tot={g['outcome_r'].sum():+.2f}R")

print()

# ── 4. JUNE 2026 TRADE LOG ──────────────────────────────────────────────────
# Find the most recent month with trades
latest_month = trades[['year','month']].drop_duplicates().sort_values(['year','month']).iloc[-1]
yr_show, mo_show = int(latest_month['year']), int(latest_month['month'])

# Also check if June 2026 has trades
june26 = trades[(trades['year']==2026) & (trades['month']==6)]
if len(june26) > 0:
    print(f"=== JUNE 2026 TRADE LOG ({len(june26)} trades) ===")
    show = june26
else:
    show = trades[(trades['year']==yr_show) & (trades['month']==mo_show)]
    print(f"=== MOST RECENT MONTH WITH TRADES: {yr_show}-{mo_show:02d} ({len(show)} trades) ===")

cols = ['date','side','or_open','or_close','or_high','or_low','or_range','or_body_ratio',
        'vol_ratio','breakout_bar_time','breakout_close','entry_bar_time','entry','stop','stop_dist','exit','outcome_r','be_triggered']
for _, row in show.iterrows():
    print()
    print(f"  Date: {row['date']}  Side: {row['side']}  OR: {row['or_low']}–{row['or_high']} (range={row['or_range']}, body_ratio={row['or_body_ratio']}, vol_ratio={row['vol_ratio']}x)")
    print(f"  OR bar: open={row['or_open']}, close={row['or_close']}")
    print(f"  Breakout bar: {row['breakout_bar_time'].strftime('%H:%M')} closes at {row['breakout_close']} → {'above OR high' if row['side']=='LONG' else 'below OR low'}")
    print(f"  Entry bar:    {row['entry_bar_time'].strftime('%H:%M')} open  → ENTER @ {row['entry']}")
    print(f"  Stop:         {row['stop']}  (dist={row['stop_dist']} pts, {round(row['stop_dist']/row['or_range']*100)}% of OR range)")
    print(f"  Exit:         {row['exit']}  →  {row['outcome_r']:+.3f}R  (BE triggered: {row['be_triggered']})")

print()
print(f"=== SKIP SUMMARY ===")
skip_df = pd.DataFrame(skips, columns=['date','reason','val1','val2','val3'])
print(skip_df['reason'].value_counts().to_string())
