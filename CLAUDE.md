# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running

```
# Backtest / analysis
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

`orb/configs.py` holds all variant configs as plain dicts. `TRAILING_M30` and `TRAILING_H1` are the two production configs; everything else is for research. New variants go here as a dict registered in `CONFIGS`, not as a new file.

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

## Live monitor invariants

- `DRY_RUN` defaults to `True` — never change the default, only override on the command line
- The `waiting_for_entry` state flag must be preserved — do not replace it with hour-arithmetic (breaks on M30 where one hour = two bars)
- `datetime.utcfromtimestamp()` must be used (not `fromtimestamp()`) to match the backtest's UTC convention
- `session_open_hour` / `end_of_session_hour` come from the config dicts in `configs.py`
- The monitor runs four arms: `CTRL-M30`, `CTRL-H1` (breakeven-lock, control) and `EXP-M30`, `EXP-H1` (trail-peak, experiment). The control arms are the live reference — do not merge or remove them. The purpose is to confirm whether the trail-peak backtested advantage holds going forward, not to diversify across four independent strategies.
- Each arm has its own state file (`orb_state_ctrl_m30.json` etc.) — do not share state between arms
- `peak_price` is stored inside `open_position` in state for trail-peak arms — do not remove it
