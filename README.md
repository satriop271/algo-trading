# Trading

## Get started (VPS or new machine)

### 1. Install prerequisites

| Software | Link | Notes |
|----------|------|-------|
| Git | https://git-scm.com/download/win | Default settings |
| Python 3.11+ | https://www.python.org/downloads/windows/ | Check "Add Python to PATH" during install |
| MetaTrader 5 | https://www.metatrader5.com/en/download | Must be running and logged in to your broker |

### 2. Clone and install

```bash
git clone https://github.com/satriop271/algo-trading.git
cd algo-trading
pip install -r requirements.txt
```

### 3. Confirm setup

```bash
python -m orb.run --config trailing_m30
```

If that prints backtest results, the setup is complete.

---

## Live monitor

```
python -m orb.live_monitor                  # DRY_RUN=True (default, safe)
python -m orb.live_monitor --dry-run false  # real orders — only when ready
```

Runs **10 arms** simultaneously on USTEC M30. Session: 14:00–23:00 UTC. Risk 1%/trade, $25k AUM start.

### Trail-based arms — enter at bar open after OR bar closes

| Arm | Entry trigger | Stop | Trail | Filter |
|-----|--------------|------|-------|--------|
| **CTRL-M30** *(control)* | OR bar direction → next bar open | OR edge | Breakeven lock at +1R | none |
| **TRAILPEAK-M30** | OR bar direction → next bar open | OR edge | 1R trail behind peak | none |
| **TIGHTRAIL-M30** | OR bar direction → next bar open | OR edge | 1R trail → 0.25R at +2R | none |
| **STEPTRAIL-M30** | OR bar direction → next bar open | OR edge | 1R trail → 0.25R at +1.5R | none |
| **BODYSTEP-M30** | OR bar direction → next bar open | OR edge | 1R trail → 0.25R at +1.5R | OR body/range ≥ 0.20 |
| **BODYSTEP-VOLFILT-M30** | OR bar direction → next bar open | OR edge | 1R trail → 0.25R at +1.5R | body ≥ 0.20 + vol < 1.5× 20d median |

### Close-breakout arms — wait for a bar to *close* through OR boundary

| Arm | Breakout window | Stop | Trail | Filter |
|-----|----------------|------|-------|--------|
| **CLOSEBREAK-W1-M30** | 14:30 close → enter 15:00 | OR ± 35% range | 1R trail → 0.25R at +1R | body ≥ 0.20 |
| **CLOSEBREAK-W2-M30** | 14:30 or 15:00 close → enter next | OR ± 35% range | 1R trail → 0.25R at +1R | body ≥ 0.20 |
| **CLOSEBREAK-W3-M30** | up to 15:30 close → enter next | OR ± 35% range | 1R trail → 0.25R at +1R | body ≥ 0.20 |
| **CLOSEBREAK-VOLFILT-M30** | 14:30 close → enter 15:00 | OR ± 35% range | 1R trail → 0.25R at +1R | body ≥ 0.20 + vol < 2.0× 20d median |

### Backtest results (USTEC M30, 2023–2026, full available history)

| Arm | N/yr | Sharpe | OOS Sharpe | MaxDD% | Exp R | Win% | MCL | Rand beat |
|-----|------|--------|-----------|--------|-------|------|-----|-----------|
| CTRL-M30 | 155 | 1.42 | 1.86 | −27.9% | +0.217R | 24% | 21 | 94% |
| TRAILPEAK-M30 | 155 | 2.07 | 2.51 | −17.9% | +0.330R | 41% | 21 | 97% |
| TIGHTRAIL-M30 | 155 | 2.45 | 2.89 | −18.8% | +0.397R | 41% | 21 | 98.5% |
| STEPTRAIL-M30 | 155 | 2.50 | 2.88 | −18.3% | +0.390R | 41% | 21 | 98.5% |
| BODYSTEP-M30 | 124 | 3.18 | 3.54 | −13.8% | +0.489R | 45% | 18 | 98.5% |
| BODYSTEP-VOLFILT-M30 | 99 | 3.89 | 4.23 | −13.5% | +0.603R | 46% | 19 | 99.5% |
| CLOSEBREAK-W1-M30 | 73 | 5.31 | 5.53 | −5.0% | +0.430R | 62% | 5 | 99.5% |
| CLOSEBREAK-W2-M30 | 95 | 4.93 | 4.59 | −6.8% | +0.391R | 62% | 5 | 98.0% |
| CLOSEBREAK-W3-M30 | 102 | 4.94 | 4.67 | −6.7% | +0.382R | 61% | 5 | 98.0% |
| **CLOSEBREAK-VOLFILT-M30** | 66 | **5.87** | **5.91** | **−5.3%** | **+0.475R** | **64%** | **5** | **100%** |

All arms positive every year (2023–2026). Concentration risk present in all arms (ORB fat-tail P&L structure — expected). CTRL-M30 is the live reference baseline, not a tradeable strategy.

## Backtest analysis

```
python -m orb.run --config trailing_m30
python -m orb.run --config trailing_h1
```

## Research

```
python research/all_arms_full_history.py    # all 10 arms on full history
python research/vol_filter_comparison.py
python research/h1_strategy_sweep.py
python research/m15_strategy_sweep.py
```

## Diagnostics

```
python tools/check_server_offset.py
python tools/check_bar_density.py M30
python tools/check_bar_density.py H1
python tools/check_session_hour.py
```

## Adding a new variant

Edit `orb/configs.py` — add a dict with the flags you want, register it in `CONFIGS`.
All flag options are documented at the top of `build_setups()` in `orb/core.py`.
