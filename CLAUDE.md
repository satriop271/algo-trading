# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

```
# Backtest — production arms
python -m orb.run --config bodystep_volfilt_m30
python -m orb.run --config closebreak_volfilt_m30

# Backtest — reference arms (for comparison only)
python -m orb.run --config trailing_m30
python -m orb.run --config trailing_h1

# Live / paper monitor (dual M30 + H1)
python -m orb.live_monitor                  # DRY_RUN=True (default, safe)
python -m orb.live_monitor --dry-run false  # real orders — only when ready

# Research scripts
python research/<script>.py

# Diagnostics
python tools/check_server_offset.py
python tools/check_bar_density.py M30
python tools/check_bar_density.py H1
python tools/check_session_hour.py
```

## Architecture

`orb/core.py` is the single source of truth for all backtest logic. Everything else imports from it — never duplicate logic into research scripts or the live monitor.

Data flows: `load_mt5_data()` → `build_setups()` → one of the `run_equity_curve*()` variants → `analyze()`.

`build_setups()` is unified across all strategy variants. Variant behaviour is controlled entirely by flags in the cfg dict (e.g. `use_trailing_stop`, `require_entry_confirm`, `partial_fraction`, `atr_buffer_mult`, `trend_series`). All cfg keys are documented in its docstring.

`analyze()` runs walk-forward, random baseline, and concentration check automatically — never call these separately.

`orb/configs.py` holds all variant configs as plain dicts. `TRAILING_M30` and `TRAILING_H1` are base templates (superseded); production configs are `BODYSTEP_VOLFILT_M30` and `CLOSEBREAK_VOLFILT_M30`. New variants go here as a dict registered in `CONFIGS`, not as a new file.

`orb/run.py` is the production backtest entry point. Do not modify its logic without explicit instruction.

`orb/live_monitor.py` polls MT5 every 60 s, processing one closed bar at a time for each of M30 and H1. State (open position, OR levels, `waiting_for_entry`) is persisted to JSON files (`orb_state_m30.json`, `orb_state_h1.json`) so restarts are safe. Session hours are read from the config dicts, not hardcoded.

## Strategy validation requirements

Every new strategy variant **must** pass all three checks before being considered valid. Do not present results without them.

### 1. Walk-forward validation
- Minimum 5 folds, out-of-sample only reported
- `analyze()` runs this automatically

### 2. Random baseline comparison
- Same trade count, same stop-dist distribution, random timing + direction
- A result that beats fewer than 75% of random simulations is weak — flag it explicitly

### 3. Concentration check
- `analyze()` prints top 10 / 20 / 50 / 100 trades as % of total profit
- Prints `WARNING — Fragile: profitability depends on top N trades` at the first tier that flips profit negative
- Prints `Concentration check passed` if none flip it
- A fragile result is not automatically disqualifying, but must be noted and discussed

### 4. Realistic execution constraints (enforced Nov 2026)
- `min_stop_pct=0.0015` is enforced in `TRAILING_M30` / `TRAILING_H1` (via `build_setups()`) to match `MIN_STOP_PCT` in `live_monitor.py` and prevent tiny pre-market/low-range stops from creating unrealistic 20×–80× leverage R-multiples
- `max_lev=4` is enforced in `run_equity_curve()` — never evaluate uncapped `1%/R` compounding alone
- `analyze()` automatically prints a `+5.0` pt round-trip slippage stress check (`slippage_stress_pts`) alongside full-period results

## Live monitor invariants

- `DRY_RUN` defaults to `True` — never change the default, only override on the command line
- The `waiting_for_entry` state flag must be preserved — do not replace it with hour-arithmetic (breaks on M30 where one hour = two bars)
- `datetime.utcfromtimestamp()` must be used (not `fromtimestamp()`) to match the backtest's UTC convention
- `session_open_hour` / `end_of_session_hour` come from the config dicts in `configs.py`
- The monitor runs four arms simultaneously on USTEC M30:
  - `BODYSTEP-VOLFILT-M30`       → state: `orb_state_bodystep_volfilt_m30.json`
  - `CLOSEBREAK-W1-M30`          → state: `orb_state_closebreak_w1_m30.json`
  - `CLOSEBREAK-VOLFILT-M30`     → state: `orb_state_closebreak_volfilt_m30.json`
  - `CLOSEBREAK-VOLFILT-V4A-M30` → state: `orb_state_closebreak_volfilt_v4a_m30.json`
- Each arm has its own state file — do not share state between arms
- V4A sizes at 2× when any of: `brk_dist<0.20`, `vol_ratio>1.30`, `rvol<2.77%` (bottom quartile). Boost reason is logged per trade.

## Gotchas

- `load_mt5_data()` prints "Loaded N bars" to stdout. Research scripts that output JSON must write to a file directly — never capture stdout, as it will be polluted.
- `orb/core.py` uses `contextlib.redirect_stdout` in some paths but not all. When in doubt, write output with `json.dump(out, open(path, 'w'))`.
