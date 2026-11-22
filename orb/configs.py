# Production configs — the two live/paper-trading variants
TRAILING_M30 = dict(
    symbol="USTEC", timeframe="M30", start_date="2024-01-01",
    min_session_bars=16, min_rest_of_day=10, lookout_bars=40,
    risk=0.01, max_lev=4, aum_0=25000, min_stop_pct=0.0015,
    use_trailing_stop=True, breakeven_trigger_r=1.0,
    session_open_hour=14, end_of_session_hour=23,
)

TRAILING_H1 = dict(
    symbol="USTEC", timeframe="H1", start_date="2024-01-01",
    min_session_bars=8, min_rest_of_day=5, lookout_bars=20,
    risk=0.01, max_lev=4, aum_0=25000, min_stop_pct=0.0015,
    use_trailing_stop=True, breakeven_trigger_r=1.0,
    session_open_hour=14, end_of_session_hour=23,
)

# Research / comparison configs
BASELINE_M30 = dict(
    symbol="USTEC", timeframe="M30", start_date="2024-01-01",
    min_session_bars=16, min_rest_of_day=10, lookout_bars=40,
    risk=0.01, max_lev=4, aum_0=25000,
    use_trailing_stop=False,
)

ENTRY_CONFIRM_M30 = dict(
    **TRAILING_M30,
    require_entry_confirm=True,
)

PARTIAL_M30 = dict(
    **TRAILING_M30,
    partial_fraction=0.5,
)

ATR_BUFFER_M30 = dict(
    **TRAILING_M30,
    atr_buffer_mult=0.05,
)

TRAIL_PEAK_M30 = dict(
    **TRAILING_M30,
    trail_peak=True, trail_r=1.0,
)

TRAIL_PEAK_H1 = dict(
    **TRAILING_H1,
    trail_peak=True, trail_r=1.0,
)

XAUUSD_M30 = dict(
    symbol="XAUUSD", timeframe="M30", start_date="2024-01-01",
    min_session_bars=16, min_rest_of_day=10, lookout_bars=40,
    risk=0.01, max_lev=4, aum_0=25000,
    use_trailing_stop=True, breakeven_trigger_r=1.0,
)

WICK_FILTER_M30 = dict(
    **TRAILING_M30,
    wick_filter_threshold=0.40,
)

WICK_FILTER_H1 = dict(
    **TRAILING_H1,
    wick_filter_threshold=0.40,
)

PARTIAL_TRAIL_PEAK_M30 = dict(
    **TRAIL_PEAK_M30,
    partial_fraction=0.5,
)

WICK_TRAIL_PEAK_M30 = dict(
    **TRAIL_PEAK_M30,
    wick_filter_threshold=0.40,
)

WICK_REVERSE_M30 = dict(
    **TRAIL_PEAK_M30,
    wick_filter_threshold=0.40,
    wick_reverse=True,
)

TRAIL_TIGHT_M30 = dict(
    **TRAIL_PEAK_M30,
    trail_r_tight=0.25,
    trail_switch_r=2.0,
)

TRAIL_STEP_M30 = dict(
    **TRAIL_PEAK_M30,
    trail_r_tight=0.25,
    trail_switch_r=1.5,
)

TRAIL_STEP_BODY_M30 = dict(
    **TRAIL_STEP_M30,
    min_or_body_ratio=0.20,
)

CLOSE_BREAKOUT_M30 = dict(
    **TRAIL_PEAK_M30,
    close_breakout=True,
    breakout_window=1,
    close_break_or_stop=True,
    close_break_stop_fraction=0.35,
    trail_r_tight=0.25,
    trail_switch_r=1.0,
    min_or_body_ratio=0.20,
)

CLOSE_BREAKOUT_W2_M30 = {**CLOSE_BREAKOUT_M30, 'breakout_window': 2}
CLOSE_BREAKOUT_W3_M30 = {**CLOSE_BREAKOUT_M30, 'breakout_window': 3}

FRACSTOP_M30 = dict(
    **TRAIL_PEAK_M30,
    stop_fraction=0.45,
)

FRACSTOP_H1 = dict(
    **TRAIL_PEAK_H1,
    stop_fraction=0.45,
)

# Volume-filtered variants — skip OR bars with vol > N × 20-day rolling median
BODYSTEP_VOLFILT_M30 = dict(
    **TRAIL_STEP_M30,
    min_or_body_ratio=0.20,
    vol_filter_threshold=1.5,
    vol_filter_window=20,
)

CLOSEBREAK_VOLFILT_M30 = dict(
    **CLOSE_BREAKOUT_M30,
    vol_filter_threshold=2.0,
    vol_filter_window=20,
    min_or_range=40,
)

CLOSEBREAK_VOLFILT_W2_M30 = dict(
    **CLOSE_BREAKOUT_W2_M30,
    vol_filter_threshold=2.0,
    vol_filter_window=20,
)

CLOSEBREAK_VOLFILT_W3_M30 = dict(
    **CLOSE_BREAKOUT_W3_M30,
    vol_filter_threshold=2.0,
    vol_filter_window=20,
)

CONFIGS = {
    "trailing_m30":      TRAILING_M30,
    "trail_peak_m30":    TRAIL_PEAK_M30,
    "trail_peak_h1":     TRAIL_PEAK_H1,
    "trailing_h1":       TRAILING_H1,
    "baseline_m30":      BASELINE_M30,
    "entry_confirm_m30": ENTRY_CONFIRM_M30,
    "partial_m30":       PARTIAL_M30,
    "atr_buffer_m30":    ATR_BUFFER_M30,
    "xauusd_m30":        XAUUSD_M30,
    "wick_filter_m30":       WICK_FILTER_M30,
    "wick_filter_h1":        WICK_FILTER_H1,
    "partial_trail_peak_m30": PARTIAL_TRAIL_PEAK_M30,
    "or_close_entry_m30":     dict(**TRAIL_PEAK_M30, entry_at_or_close=True),
    "or_mid_stop_m30":        dict(**TRAIL_PEAK_M30, stop_at_or_mid=True),
    "wick_trail_peak_m30":   WICK_TRAIL_PEAK_M30,
    "wick_reverse_m30":      WICK_REVERSE_M30,
    "wick_reverse_h1":       dict(**TRAIL_PEAK_H1, wick_filter_threshold=0.40, wick_reverse=True),
    "trail_tight_m30":       TRAIL_TIGHT_M30,
    "trail_step_m30":        TRAIL_STEP_M30,
    "trail_step_body_m30":   TRAIL_STEP_BODY_M30,
    "close_breakout_m30":    CLOSE_BREAKOUT_M30,
    "close_breakout_w2_m30": CLOSE_BREAKOUT_W2_M30,
    "close_breakout_w3_m30": CLOSE_BREAKOUT_W3_M30,
    "fracstop_m30":          FRACSTOP_M30,
    "fracstop_h1":           FRACSTOP_H1,
    "bodystep_volfilt_m30":       BODYSTEP_VOLFILT_M30,
    "closebreak_volfilt_m30":     CLOSEBREAK_VOLFILT_M30,
    "closebreak_volfilt_w2_m30":  CLOSEBREAK_VOLFILT_W2_M30,
    "closebreak_volfilt_w3_m30":  CLOSEBREAK_VOLFILT_W3_M30,
}
