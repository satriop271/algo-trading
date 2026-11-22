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
python -m orb.run --config closebreak_volfilt
```

If that prints backtest results, the setup is complete.

---

## Live monitor

```
python -m orb.live_monitor                  # DRY_RUN=True (default, safe)
python -m orb.live_monitor --dry-run false  # real orders — only when ready
```

Runs **4 arms** simultaneously on USTEC M30. Session: 14:00–23:00 UTC. Base risk 1%/trade, $25k AUM start.

### Active arms

| Arm | Role | Entry | Stop | Trail | Filter | Sizing |
|-----|------|-------|------|-------|--------|--------|
| **BODYSTEP-VOLFILT-M30** | Trail family reference | OR bar direction → next bar open | OR edge | 1R → 0.25R at +1.5R | body ≥ 0.20 + vol < 1.5× 20d med | flat 1% |
| **CLOSEBREAK-W1-M30** | Unfiltered CLOSEBREAK reference | 14:30 close breaks OR → enter 15:00 | OR ± 35% range | 1R → 0.25R at +1R | body ≥ 0.20 | flat 1% |
| **CLOSEBREAK-VOLFILT-M30** | Primary flat-sizing arm | 14:30 close breaks OR → enter 15:00 | OR ± 35% range | 1R → 0.25R at +1R | body ≥ 0.20 + vol < 2.0× + OR ≥ 40pts | flat 1% |
| **CLOSEBREAK-VOLFILT-V4A-M30** | Primary variable-sizing arm | same as VOLFILT | same | same | same | **2% when dist<20% OR vol>1.3× OR rvol<2.77%, else 1%** |

### Equity curve (2023–2026, log scale)

![Equity curve — all arms vs buy & hold](docs/equity_curve.png)

> All arms started at $25k, 1% base risk per trade. Buy & Hold normalized to same start. Log scale shows growth rate, not absolute dollars. Drawdown panel below the chart shows peak-to-trough % for each arm.
>
> **Key reads:**
> - BODYSTEP-VOLFILT ends highest ($239k, +856%) due to ~2× more trades/yr and fat-tail trailing stop wins
> - CLOSEBREAK-VOLFILT-V4A ends at $162k with tighter drawdowns and higher Sharpe (3.56 vs 2.53 annualised) — more efficient per unit of risk
> - Buy & Hold ends at $66k (+166%) — all arms beat it by a wide margin
> - The 2025–2026 acceleration is visible in all arms; BODYSTEP shows the steepest slope due to two +17R outlier trades in early 2026

### Monte Carlo simulation (5,000 paths · 3yr forward · $25k start · 1% base risk)

![Monte Carlo — all arms, percentile bands](docs/mc_chart.png)

> Bootstrap MC: each of the 5,000 paths resamples the arm's actual trade return distribution (with replacement) and runs it forward 3 years at the historical trade frequency. Shaded bands show 5–95th percentile (outer) and 25–75th percentile (inner). Median path is the solid line.
>
> **Key reads:**
> - Every arm: 100% of paths end above $25k starting capital — the edge is robust
> - BODYSTEP (blue) has the widest fan — more trades/yr means faster compounding but also more sequence-of-returns variance. Median $172k (+588%)
> - V4A (red) sits just below BODYSTEP at median $126k (+404%) with a much tighter band — the 2× sizing on selective trades lifts the median without widening the distribution much
> - CLOSEBREAK-W1 and VOLFILT (purple/green) are the safest: VOLFILT median max drawdown is only −4.4%, ruin risk (−20% DD) is 0%
> - BODYSTEP is the only arm with measurable ruin risk: 1.3% of paths hit a −20% drawdown at some point over 3 years — acceptable at 1% base risk, worth monitoring if sizing up

### Backtest results (USTEC M30, 2023–2026, ~3.5 years)

| Arm | N/yr | Sharpe | OOS Sharpe | MaxDD | Exp R | Win% | MCL | Rand beat |
|-----|------|--------|-----------|-------|-------|------|-----|-----------|
| BODYSTEP-VOLFILT-M30 | 99 | 3.89 | 4.23 | −13.5% | +0.603R | 46% | 19 | 99.5% |
| CLOSEBREAK-W1-M30 | 73 | 5.31 | 5.53 | −5.0% | +0.430R | 62% | 5 | 99.5% |
| **CLOSEBREAK-VOLFILT-M30** | 49 | **6.45** | **6.85** | **−4.5%** | **+0.512R** | **67%** | **5** | **98%** |
| CLOSEBREAK-VOLFILT-V4A-M30 | 49† | 3.56 | — | −8.4% | +0.968R | 67% | 5 | 100% |

† Base trade count is 49/yr. N2x/yr (trades sized at 2%) = 34.0/yr. Boost reason logged per trade — dist, vol, rvol, or any combination.

All arms positive every year (2023–2026). Concentration risk present in all arms (ORB fat-tail P&L — expected).

### Nov 2026 retest & 5-month OOS check (`2026-06-23` → `2026-11-22`, `USTECm` M30, 1.7 pt spread)

True out-of-sample check over 5 untested months during a **−15.84%** `USTECm` selloff (`30,335 → 25,530`). All 4 arms remained profitable (carried primarily by shorts and November trend-day runners):

| Arm | OOS Trades | OOS WR | OOS Exp R | OOS Total R | OOS Return *(1%/R)* | OOS MaxDD | 2023–2026 OOS Sharpe | Rand beat |
|-----|-----------:|-------:|----------:|------------:|--------------------:|----------:|---------------------:|----------:|
| **BODYSTEP-VOLFILT-M30** | 51 | 41.2% | +0.418R | +21.3R | +21.8% | −9.0% | 4.04 | 100.0% |
| **CLOSEBREAK-W1-M30** | 37 | 59.5% | +0.398R | +14.7R | +15.2% | −6.1% | 5.02 | 100.0% |
| **CLOSEBREAK-VOLFILT-M30** | 33 | 57.6% | +0.347R | +11.5R | +11.5% | −6.1% | 5.73 | 100.0% |
| **CLOSEBREAK-VOLFILT-V4A-M30** | 33 | 57.6% | +0.395R | +13.0R | +13.0% | −8.9% | — | — |

**Key findings from the Nov 2026 audit:**
- **`rvol < 2.77%` stayed silent (0/33 triggers)** in the high-vol selloff (`rvol` ranged `3.69%–7.52%`) — confirmed as a feature, not a bug: short rolling windows (`60d` Q25) fired 6 extra trades at `0%` WR (`−5.39R`). Keep static `2.77%` or `roll-252d Q25` (`100%` perm beat, identical `+198.0R`).
- **Broker symbol & 2021–2022 data note:** Current broker feed uses `USTECm`. In 2020–2023 sessions had 15 M30 bars (`< min_session_bars=16`), which hid 2021–2022; relaxing `min_session_bars=14` unlocks the full 8-year history (`2019–2026`), where `BODYSTEP-VOLFILT` was positive **8/8 years** (`+351.2R`).

### Candidate live portfolio: 50/50 `BODYSTEP-VOLFILT` + `CLOSEBREAK-W1`

> **Note:** May use / try running a simplified **2-arm 50/50 pair (`BODYSTEP-VOLFILT-M30` + `CLOSEBREAK-W1-M30`)** instead of all 4 arms. Daily return correlation between `BODYSTEP` and `CLOSEBREAK-W1` is only **`0.18`** (vs. `0.66–0.95` among the `CLOSEBREAK` variants), so pairing them cuts drawdowns and turns all **8/8 calendar years (`2019–2026`) positive** while keeping fewer filters.

| Allocation (`BS + W1`) | 8yr CAGR *(19–26)* | 8yr MaxDD | 2023–2026 CAGR | 2023–2026 MaxDD | Daily Sharpe *(8yr / 23–26)* | Last 5m OOS | 3yr MC `P(DD>50%)` |
|------------------------|-------------------:|----------:|---------------:|----------------:|-----------------------------:|------------:|-------------------:|
| **1% total** (`0.5% + 0.5%`) | +36.7% | −18.7% | +56.5% | −14.3% | 1.76 / 2.41 | +19.5% *(−5.8% DD)* | 0.0% |
| **2% total** (`1.0% + 1.0%`) | +81.9% | −34.5% | +138.2% | −26.8% | 1.76 / 2.41 | +40.8% *(−11.4% DD)* | 0.0% |

*(Fractional compounding, `1.7` pt spread, `min_session_bars=14`, before live slippage. Keep total risk ≤ 2% — above 3% ruin risk rises sharply.)*

### Change notes (Nov 2026)

- **Enforced `min_stop_pct = 0.0015` in backtests (`orb/core.py`, `orb/configs.py`):** Aligned backtests with `MIN_STOP_PCT = 0.0015` in `orb/live_monitor.py` so tiny stops (< 0.15% of price) cannot inflate R-multiples via unrealistic `20×–80×` implied leverage.
- **Added automatic `+5.0` pt slippage stress check to `analyze()` (`orb/core.py`):** Every backtest now prints a `+5.0` pt round-trip slippage stress row alongside full-period results so real-world fill friction is always visible.
- **Kept `Fixed 14:00 UTC` over `DST 09:00 NY`:** An audit showed `DST 09:00 NY` appeared stronger uncapped only because `47.1%` of its pre-market stops fell below the `0.15%` stop floor; once `min_stop_pct=0.0015` and `max_lev=4` were enforced, `Fixed 14:00 UTC` outperformed (`+30.0%` vs `+24.6%` CAGR, lower MaxDD) while avoiding 9:30 AM open slippage in Summer.

### Sizing signals (V3 / V4a)

2% risk is triggered when **any** of the following conditions are true at entry:

| Signal | Measured on | Threshold | Validated |
|--------|------------|-----------|-----------|
| `dist < 20%` | 14:30 breakout bar | Close < 20% of OR range past OR edge | Perm Z=3.07, 99.9% |
| `vol > 1.3×` | 14:00 OR bar volume | Vol > 1.3× rolling 20d median | Perm Z=1.83, 96.4% |
| `rvol < 2.77%` *(V4a only)* | 20d annualized std of OR bar returns | Below bottom quartile | Perm Z=3.92, 100% |

### Arms removed (validated, then superseded)

| Arm | Superseded by | Key finding |
|-----|--------------|-------------|
| CTRL-M30 | — | 24% WR, MCL=21, MaxDD −27.9%. Breakeven lock alone has no edge. |
| TRAILPEAK-M30 | TIGHTRAIL → STEPTRAIL | Each trail refinement strictly dominates. |
| TIGHTRAIL-M30 | STEPTRAIL | Tighten at 1.5R > 2.0R. |
| STEPTRAIL-M30 | BODYSTEP-VOLFILT | Body filter + vol filter both validated independently. |
| BODYSTEP-M30 | BODYSTEP-VOLFILT | Vol filter improves Sharpe 3.18→3.89. |
| CLOSEBREAK-W2-M30 | CLOSEBREAK-W1 | More breakout-window time = worse quality. W1 dominates strictly. |
| CLOSEBREAK-W3-M30 | CLOSEBREAK-W1 | Same as above. |
| CLOSEBREAK-VOLFILT-V2-M30 | V4a | V4a is a strict superset — every trade V2 sizes at 2×, V4a also sizes at 2×. |
| CLOSEBREAK-VOLFILT-V3-M30 | V4a | Same as V2 — V4a subsumes all V3 sizing decisions plus adds rvol signal. |

---

## Backtest

```
python -m orb.run --config closebreak_volfilt
python -m orb.run --config bodystep_volfilt
```

## Research scripts

```
python research/institutional_sweep_all5.py     # 5-signal institutional sweep
python research/institutional_v4_deepdive.py    # V4a deep-dive validation
python research/rvol_window_sweep.py            # realized vol window sensitivity
python research/arm_report.py                   # full edge/expectancy report all arms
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
