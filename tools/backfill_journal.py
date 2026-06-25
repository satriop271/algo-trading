"""
One-shot backfill of journal.csv with the six historical experiments
conducted before the journal existed.

Run once from the project root:
    python tools/backfill_journal.py

Safe to re-run only if journal.csv doesn't exist yet — it appends, so
running twice would duplicate the history. Delete journal.csv first if
you need to regenerate.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from orb.core import log_experiment

JOURNAL = "journal.csv"

if os.path.exists(JOURNAL):
    print(f"{JOURNAL} already exists — aborting to avoid duplicating history.")
    print("Delete it first if you want to regenerate from scratch.")
    sys.exit(1)

# Each entry is (result_dict, idea_type, notes).
# Metrics are approximate — we don't have the exact numbers from the original
# runs, so key outcomes (outcome verdict, fragility, direction) are recorded
# faithfully; continuous values are left blank where unknown.
UNKNOWN = "unknown (pre-journal, not re-run)"

HISTORY = [
    (
        dict(
            label="trend_filter_m30",
            trades=UNKNOWN, final_aum=None, cagr=None, sharpe=None, maxdd=None,
            wf_cagr=None, random_pct_beaten=None, concentration_fragile_at=None,
        ),
        "new_idea",
        "FAILED. MA50 daily trend filter. Counter-trend trades remained independently "
        "profitable — filtering them hurt overall expectancy. Trend filter adds no edge "
        "on this instrument/timeframe.",
    ),
    (
        dict(
            label="atr_buffer_m30",
            trades=UNKNOWN, final_aum=None, cagr=None, sharpe=None, maxdd=None,
            wf_cagr=None, random_pct_beaten=None, concentration_fragile_at=None,
        ),
        "param_variant",
        "FAILED. 5% daily ATR buffer added to initial stop distance. Wider stops forced "
        "smaller position sizes on every trade; cost exceeded the benefit of fewer "
        "false stop-outs. Net effect negative.",
    ),
    (
        dict(
            label="partial_close_m30",
            trades=UNKNOWN, final_aum=None, cagr=None, sharpe=None, maxdd=None,
            wf_cagr=None, random_pct_beaten=None, concentration_fragile_at=None,
        ),
        "new_idea",
        "FAILED. 50% partial close at +1R, trail remainder. Capped the exact large "
        "winners the edge depends on — concentration check showed profitability depends "
        "on top trades, and partial close cut those in half. Directly contradicts the "
        "concentration structure of the strategy.",
    ),
    (
        dict(
            label="entry_confirm_m30",
            trades=UNKNOWN, final_aum=None, cagr=None, sharpe=None, maxdd=None,
            wf_cagr=None, random_pct_beaten=None, concentration_fragile_at=None,
        ),
        "new_idea",
        "FAILED. Entry confirmation filter: next bar after OR must close in OR direction. "
        "Filtered out trades that pull back before running — precisely the ones that "
        "eventually became big winners. Reduced trade count significantly with no "
        "improvement in win rate or expectancy.",
    ),
    (
        dict(
            label="trailing_m30",
            trades=507, final_aum=None, cagr=None, sharpe=None, maxdd=None,
            wf_cagr=None, random_pct_beaten=None, concentration_fragile_at=None,
        ),
        "new_idea",
        "WORKED — promoted to production baseline. OOS Sharpe 3.47 (scorecard run). "
        "Trailing-to-breakeven stop: once trade reaches +1R, stop locked at entry. "
        "Eliminates full -1R losses on trades that initially run in our favour. "
        "Validated on both M30 and H1. Now TRAILING_M30/TRAILING_H1 in configs.py "
        "and running as control arms in live monitor.",
    ),
    (
        dict(
            label="trail_peak_m30",
            trades=507, final_aum=None, cagr=None, sharpe=None, maxdd=None,
            wf_cagr=None, random_pct_beaten=None, concentration_fragile_at=None,
        ),
        "new_idea",
        "WORKED — current best, promoted to experiment arms in live monitor. "
        "OOS Sharpe 4.74 vs control 3.47 (scorecard run); robustness score 90.7. "
        "After +1R trigger, trails stop 1R behind running peak instead of locking at entry. "
        "Captures more of large winning days. Same 507-trade sample as trailing_m30. "
        "Live monitor running CTRL-M30/H1 (control) vs EXP-M30/H1 (experiment) "
        "to confirm backtested advantage holds forward.",
    ),
]

for result, idea_type, notes in HISTORY:
    # Fill in placeholder timestamp from before the project was structured
    log_experiment(result, idea_type=idea_type, notes=notes)

print(f"Backfilled {len(HISTORY)} entries into {JOURNAL}.")
