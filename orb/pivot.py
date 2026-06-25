"""
Stagnation detector and pivot suggester.

Reads journal.csv after each backtest run and evaluates four triggers:
  T1  Improvement plateau  -- param_variant runs with no Sharpe improvement
  T2  Overfitting proxy    -- OOS/IS CAGR ratio < 0.5 on most recent row
  T3  Cost defeat          -- edge exists (random_pct_beaten >= 50) but net CAGR <= 0
  T4  Tail risk            -- fragile_at is populated (concentration fragility)

Each trigger returns one of three states:
  "fired"    -- real data present and condition met
  "no_data"  -- relevant columns blank/unknown on all qualifying rows
  "clear"    -- real data present, condition not met

Output distinguishes "no stagnation" (clear) from "not enough data yet" (no_data).
"""
import os
import textwrap
import pandas as pd


_NUMERIC_COLS = [
    "cagr_pct", "sharpe", "maxdd_pct", "wf_cagr_pct",
    "random_pct_beaten", "fragile_at",
]

# ---------------------------------------------------------------------------
# Journal loader
# ---------------------------------------------------------------------------

def _load_journal(path="journal.csv"):
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", encoding_errors="replace")
    for col in _NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Four trigger checkers -- each returns (state, detail_str)
# state: "fired" | "no_data" | "clear"
# ---------------------------------------------------------------------------

def _check_plateau(df):
    """T1: param_variant rows with real sharpe -- 3+ consecutive with no improvement."""
    pv = df[df["idea_type"] == "param_variant"].copy() if "idea_type" in df.columns else pd.DataFrame()
    if pv.empty:
        return "no_data", "No param_variant rows in journal"

    real = pv[pd.notna(pv["sharpe"])] if "sharpe" in pv.columns else pd.DataFrame()
    if len(real) < 3:
        return "no_data", (
            f"Only {len(real)} param_variant row(s) with real sharpe "
            f"(need 3 to assess plateau)"
        )

    sharpes = real["sharpe"].tolist()
    best = sharpes[0]
    streak = 0
    for s in sharpes[1:]:
        if s > best:
            best = s
            streak = 0
        else:
            streak += 1
    if streak >= 2:   # 3 consecutive = prior best + 2 non-improvements
        return "fired", (
            f"Last {streak + 1} param_variant runs failed to beat best Sharpe "
            f"({best:.3f}) -- parameter tuning has plateaued"
        )
    return "clear", f"No plateau -- best Sharpe {best:.3f} still improving"


def _check_overfitting(df):
    """T2: most recent row with both cagr_pct and wf_cagr_pct -- OOS/IS ratio < 0.5."""
    if "cagr_pct" not in df.columns or "wf_cagr_pct" not in df.columns:
        return "no_data", "cagr_pct / wf_cagr_pct columns missing"

    both = df[pd.notna(df["cagr_pct"]) & pd.notna(df["wf_cagr_pct"])]
    if both.empty:
        return "no_data", "No rows with both cagr_pct and wf_cagr_pct populated"

    row = both.iloc[-1]
    is_cagr  = row["cagr_pct"]
    oos_cagr = row["wf_cagr_pct"]

    if is_cagr <= 0:
        return "no_data", f"IS CAGR non-positive ({is_cagr:.1f}%) -- ratio undefined"

    ratio = oos_cagr / is_cagr
    if ratio < 0.5:
        return "fired", (
            f"OOS/IS CAGR ratio = {ratio:.2f} on '{row['label']}' "
            f"({oos_cagr:.1f}% OOS vs {is_cagr:.1f}% IS) -- significant overfitting"
        )
    return "clear", f"OOS/IS CAGR ratio = {ratio:.2f} -- acceptable degradation"


def _check_cost_defeat(df):
    """T3: most recent row where edge exists (random >= 50) but net CAGR <= 0."""
    if "random_pct_beaten" not in df.columns or "cagr_pct" not in df.columns:
        return "no_data", "random_pct_beaten / cagr_pct columns missing"

    both = df[pd.notna(df["random_pct_beaten"]) & pd.notna(df["cagr_pct"])]
    if both.empty:
        return "no_data", "No rows with both random_pct_beaten and cagr_pct populated"

    row = both.iloc[-1]
    rnd  = row["random_pct_beaten"]
    cagr = row["cagr_pct"]

    if rnd >= 50 and cagr <= 0:
        return "fired", (
            f"'{row['label']}': directional edge present (beats {rnd:.1f}% of random) "
            f"but net CAGR = {cagr:.1f}% -- execution costs defeating the edge"
        )
    return "clear", (
        f"No cost defeat -- random_pct_beaten={rnd:.1f}% "
        f"cagr_pct={cagr:.1f}%"
    )


def _check_tail_risk(df):
    """T4: most recent row with a real fragile_at value."""
    if "fragile_at" not in df.columns:
        return "no_data", "fragile_at column missing"

    real = df[pd.notna(df["fragile_at"])]
    if real.empty:
        return "no_data", "No rows with fragile_at populated"

    row = real.iloc[-1]
    n   = int(row["fragile_at"])
    if n <= 20:
        severity = "severe"
    elif n <= 50:
        severity = "moderate"
    else:
        severity = "mild"
    return "fired", (
        f"'{row['label']}': profitability depends on top {n} trades ({severity} concentration)"
    )


# ---------------------------------------------------------------------------
# Pivot suggestions -- keyed by highest-priority trigger fired
# T1 > T2 > T3 > T4
# ---------------------------------------------------------------------------

_PIVOTS = {
    "T1": (
        "archetype_switch",
        "Plateau detected on parameter tuning. Consider an archetype switch: "
        "instead of refining breakout-momentum parameters, test the inverse signal: "
        "fade the OR close direction (short when OR closes up, expecting reversion to "
        "the OR midpoint). Same session timing, same stop logic, inverted entry thesis. "
        "This tests whether the ORB edge is in the direction or in the volatility event itself.",
    ),
    "T2": (
        "assumption_inversion",
        "Overfitting signal detected. Consider inverting the single-bar OR assumption: "
        "use a multi-bar OR (first 2-3 session bars) to define the range. "
        "This reduces sensitivity to any one bar's close direction and forces a wider, "
        "more stable range before committing to a side -- directly addressing the IS/OOS gap.",
    ),
    "T3": (
        "objective_reframe",
        "Cost defeat detected. Reframe objective from CAGR to trade selectivity: "
        "add a minimum OR-range filter (skip days where OR range < N% of price) "
        "to trade only high-conviction setups where the gross edge comfortably exceeds "
        "the spread. Fewer trades, but each one earns more than it costs.",
    ),
    "T4": (
        "objective_reframe",
        "Concentration risk detected. Two options -- choose the more actionable: "
        "(a) Extend ORB to a second uncorrelated instrument (e.g. XAUUSD). "
        "The M30/H1 split already demonstrated this pattern: splitting across timeframes "
        "diluted single-source P&L dominance. A second instrument applies the same logic "
        "across a genuinely uncorrelated signal source. "
        "(b) Re-test partial-close against the trail-peak baseline. Partial close failed "
        "against breakeven-lock because it capped winners that then sat at a static stop. "
        "Against trail-peak the remainder continues trailing after the partial exit -- "
        "the original failure condition no longer applies. This is the only untested "
        "combination remaining in the journal.",
    ),
}

_PRIORITY = ["T1", "T2", "T3", "T4"]


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def detect_stagnation(journal_path="journal.csv"):
    df = _load_journal(journal_path)

    checks = {
        "T1": _check_plateau(df),
        "T2": _check_overfitting(df),
        "T3": _check_cost_defeat(df),
        "T4": _check_tail_risk(df),
    }

    fired    = [t for t, (state, _) in checks.items() if state == "fired"]
    no_data  = [t for t, (state, _) in checks.items() if state == "no_data"]

    pivot_type = pivot_suggestion = None
    for t in _PRIORITY:
        if t in fired:
            pivot_type, pivot_suggestion = _PIVOTS[t]
            break

    return {
        "triggers_fired":   fired,
        "triggers_no_data": no_data,
        "stagnation":       bool(fired),
        "trigger_details":  {t: detail for t, (_, detail) in checks.items()},
        "pivot_type":       pivot_type,
        "pivot_suggestion": pivot_suggestion,
    }


def format_pivot_report(report):
    W = 66
    lines = ["", "-" * W]

    if report["stagnation"]:
        lines.append("  STAGNATION DETECTED")
        for t in report["triggers_fired"]:
            lines.append(f"  [{t} FIRED] {report['trigger_details'][t]}")
        lines.append("")
        lines.append(f"  Suggested pivot: {report['pivot_type'].upper().replace('_', ' ')}")
        for chunk in textwrap.wrap(report["pivot_suggestion"], 62):
            lines.append(f"    {chunk}")
    else:
        all_triggers = ["T1", "T2", "T3", "T4"]
        clear = [t for t in all_triggers
                 if t not in report["triggers_fired"]
                 and t not in report["triggers_no_data"]]
        if clear:
            no_data = report["triggers_no_data"]
            evaluated_str = ", ".join(
                f"{t} evaluated: {report['trigger_details'][t]}" for t in clear
            )
            nd_str = (f"  Other triggers lack sufficient history: {', '.join(no_data)}."
                      if no_data else "")
            lines.append(f"  No stagnation pattern detected ({evaluated_str}).")
            if nd_str:
                lines.append(nd_str)
        else:
            lines.append("  No stagnation detected.")

    if report["triggers_no_data"]:
        lines.append("")
        lines.append("  Triggers without enough data yet:")
        for t in report["triggers_no_data"]:
            lines.append(f"  [{t} NO DATA] {report['trigger_details'][t]}")

    lines.append("-" * W)
    return "\n".join(lines)


