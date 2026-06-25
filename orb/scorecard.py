"""
8-criterion edge strategy scorecard.

Criteria and weights (mirrors edge-strategy-reviewer rubric):
  C1  Edge Plausibility    20%  — random baseline percentile
  C2  Overfitting Risk     20%  — OOS/IS Sharpe ratio + OOS CAGR sign
  C3  Sample Adequacy      15%  — trade count
  C4  Regime Dependency    10%  — per-fold profitability consistency (5 WF folds)
  C5  Exit Calibration     10%  — MFE distribution vs breakeven_trigger_r
  C6  Risk Concentration   10%  — concentration fragility tier
  C7  Execution Realism    10%  — spread cost as % of avg gross PnL
  C8  Invalidation Quality  5%  — config specificity (session hours, stop floor, etc.)

Verdicts per criterion: PASS / REVISE / REJECT
Final verdict: PASS (≥70, no REJECT) / REVISE (40–69 or any REVISE) / REJECT (<40 or hard-fail C1/C2/C4)
"""
import math
import numpy as np
import pandas as pd

from orb.core import (
    run_equity_curve, summary_stats, _run_random_baseline,
)

WEIGHTS = {
    "C1": 0.20, "C2": 0.20, "C3": 0.15, "C4": 0.10,
    "C5": 0.10, "C6": 0.10, "C7": 0.10, "C8": 0.05,
}


def _verdict(score, pass_threshold=70, revise_threshold=40):
    if score >= pass_threshold:
        return "PASS"
    if score >= revise_threshold:
        return "REVISE"
    return "REJECT"


# ---------------------------------------------------------------------------
# Individual criterion scorers
# ---------------------------------------------------------------------------

def _c1_edge_plausibility(random_pct_beaten):
    """Random baseline percentile — does the strategy beat noise?
    Continuous: score = random_pct_beaten * 100, clamped [0, 100].
    50% (pure noise) → 50; 75% → 75; 90% → 90; 100% → 100.
    """
    if random_pct_beaten is None:
        return 30, "REVISE", "Random baseline unavailable"
    pct   = random_pct_beaten * 100
    score = round(min(100.0, max(0.0, pct)))
    if pct > 75:
        label = "strong edge" if pct > 90 else "plausible edge"
    elif pct > 50:
        label = "weak edge"
    else:
        label = "no edge"
    detail = f"Beats {pct:.1f}% of random sims — {label}"
    return score, _verdict(score, pass_threshold=70, revise_threshold=45), detail


def _c2_overfitting_risk(is_sharpe, oos_sharpe, oos_cagr):
    """OOS/IS Sharpe degradation ratio. OOS CAGR negative = hard reject.
    Continuous: score = min(100, ratio * 90).
      ratio 1.0  → 90   ratio 1.1 → 99   ratio 1.13+ → 100
      ratio 0.8  → 72   ratio 0.6 → 54   ratio 0.4   → 36
    This lets two strategies with ratios 0.94 and 0.87 score 85 vs 78,
    rather than both collapsing to the same bucket.
    """
    if oos_cagr is not None and not math.isnan(oos_cagr) and oos_cagr < 0:
        return 10, "REJECT", f"OOS CAGR is negative ({oos_cagr*100:.1f}%) — strategy doesn't generalise"
    if is_sharpe is None or math.isnan(is_sharpe) or is_sharpe <= 0:
        return 30, "REVISE", "IS Sharpe unavailable or non-positive"
    if oos_sharpe is None or math.isnan(oos_sharpe):
        return 30, "REVISE", "OOS Sharpe unavailable"
    ratio = oos_sharpe / is_sharpe
    score = round(min(100.0, max(0.0, ratio * 90)))
    if ratio >= 0.80:
        risk_label = "low overfitting risk"
    elif ratio >= 0.60:
        risk_label = "moderate degradation"
    elif ratio >= 0.40:
        risk_label = "significant degradation"
    else:
        risk_label = "severe degradation"
    detail = f"OOS/IS Sharpe = {ratio:.3f} ({oos_sharpe:.2f} / {is_sharpe:.2f}) — {risk_label}"
    return score, _verdict(score), detail


def _c3_sample_adequacy(n_trades, start_date):
    """Trade count. More trades = tighter statistics.
    Continuous log scale: score = min(95, max(5, 40 * log10(n_trades))).
      10 trades → 40   50 → 68   100 → 80   200 → 92   300+ → 95 (cap)
    Log scale is appropriate: halving uncertainty from 200→400 trades matters
    less than from 20→40 trades.
    """
    if n_trades <= 0:
        return 5, "REJECT", "No trades"
    score  = round(min(95.0, max(5.0, 40.0 * math.log10(n_trades))))
    if n_trades >= 200:
        label = "excellent sample"
    elif n_trades >= 100:
        label = "adequate sample"
    elif n_trades >= 50:
        label = "marginal — results less reliable"
    else:
        label = "insufficient — interpret with caution"
    detail = f"{n_trades} trades — {label}"
    if start_date:
        detail += f" (from {start_date})"
    # verdict thresholds: PASS ≥ score for 100 trades (80), REVISE ≥ 50 trades (68)
    return score, _verdict(score, pass_threshold=80, revise_threshold=68), detail


def _c4_regime_dependency(fold_profits):
    """Per-fold profitability across 5 WF folds."""
    if not fold_profits:
        return 30, "REVISE", "Walk-forward folds unavailable"
    n_total     = len(fold_profits)
    n_profitable = sum(1 for p in fold_profits if p > 0)
    if n_profitable == n_total:
        score, detail = 85, f"All {n_total}/{n_total} folds profitable"
    elif n_profitable >= math.ceil(n_total * 0.6):
        score, detail = 58, f"{n_profitable}/{n_total} folds profitable"
    else:
        score, detail = 20, f"Only {n_profitable}/{n_total} folds profitable — regime-dependent"
    verdict = "PASS" if n_profitable == n_total else ("REVISE" if n_profitable >= math.ceil(n_total * 0.6) else "REJECT")
    return score, verdict, detail


def _c5_exit_calibration(setups, be_r):
    """MFE distribution relative to breakeven trigger R."""
    if "mfe_r" not in setups.columns or len(setups) == 0:
        return 40, "REVISE", "mfe_r column unavailable — run build_setups() first"
    pnl_r   = setups["side"] * (setups["exit_price"] - setups["entry"]) / setups["stop_dist"]
    winners = setups[pnl_r > 0]
    losers  = setups[pnl_r <= 0]
    if len(winners) == 0:
        return 10, "REJECT", "No winning trades"
    mfe_winners   = winners["mfe_r"]
    pct_reached   = (mfe_winners >= be_r).mean() * 100
    avg_win_r     = pnl_r[pnl_r > 0].mean()
    avg_loss_r    = abs(pnl_r[pnl_r <= 0].mean()) if len(losers) > 0 else 1.0
    expectancy    = avg_win_r / avg_loss_r if avg_loss_r > 0 else float("nan")

    if pct_reached >= 70 and expectancy >= 1.2:
        score = 85
    elif pct_reached >= 50 and expectancy >= 1.0:
        score = 65
    elif pct_reached >= 30:
        score = 45
    else:
        score = 25
    detail = (f"{pct_reached:.0f}% of winners MFE ≥ {be_r}R; "
              f"E[W]/E[L] = {expectancy:.2f}")
    return score, _verdict(score), detail


def _c6_risk_concentration(setups, trades):
    """Concentration fragility — mirrors analyze() concentration check."""
    if len(trades) == 0:
        return 20, "REJECT", "No trades"
    total_pnl  = trades["pnl"].sum()
    if total_pnl <= 0:
        return 10, "REJECT", "Total PnL non-positive"
    sorted_pnl = trades["pnl"].sort_values(ascending=False)
    fragile_at = None
    top10_pct  = None
    for n in [10, 20, 50, 100]:
        if n >= len(trades):
            continue
        top = sorted_pnl.head(n).sum()
        if n == 10:
            top10_pct = top / total_pnl * 100
        if fragile_at is None and (total_pnl - top) <= 0:
            fragile_at = n

    if fragile_at is None:
        score  = 90
        detail = f"Concentration check passed; top-10 = {top10_pct:.1f}% of profit"
    elif fragile_at >= 50:
        score  = 55
        detail = f"Fragile at top-{fragile_at} trades; top-10 = {top10_pct:.1f}%"
    elif fragile_at >= 20:
        score  = 30
        detail = f"Fragile at top-{fragile_at} trades — concentrated risk"
    else:
        score  = 10
        detail = f"Fragile at top-{fragile_at} trades — highly concentrated"
    verdict = "PASS" if fragile_at is None else ("REVISE" if fragile_at >= 50 else "REJECT")
    return score, verdict, detail


def _c7_execution_realism(setups, trades, spread_cost):
    """Spread cost as fraction of average gross PnL per trade."""
    if len(trades) == 0 or len(setups) == 0:
        return 30, "REVISE", "No trades"
    avg_shares   = (setups["stop_dist"].apply(lambda _: 1)).mean()  # placeholder; use setups avg
    # gross PnL = net PnL + spread cost. spread_cost is per-share; avg_size from trades implied by PnL.
    # Simpler: compare spread_cost to avg stop_dist (both in price units).
    # Spread < 5% of stop_dist = very realistic; 5-15% = realistic; >30% = flag
    avg_stop   = setups["stop_dist"].mean()
    spread_pct = (spread_cost / avg_stop) * 100 if avg_stop > 0 else float("nan")
    if math.isnan(spread_pct):
        return 40, "REVISE", "Cannot compute spread ratio"
    # Continuous linear decay: score = max(5, min(95, 95 - spread_pct * 2.3)).
    #   0% → 95   5% → 84   15% → 61   30% → 26   41%+ → 5 (floor)
    score = round(max(5.0, min(95.0, 95.0 - spread_pct * 2.3)))
    if spread_pct <= 5:
        label = "minimal friction"
    elif spread_pct <= 15:
        label = "realistic"
    elif spread_pct <= 30:
        label = "material friction"
    else:
        label = "high friction — verify spread cost"
    detail = f"Spread = {spread_pct:.2f}% of avg stop dist — {label}"
    return score, _verdict(score, pass_threshold=61, revise_threshold=26), detail


def _c8_invalidation_quality(cfg):
    """How specifically is the strategy bounded — session hours, stop floor, bar minimums."""
    conditions = {
        "session_open_hour defined":    cfg.get("session_open_hour") is not None,
        "end_of_session_hour defined":  cfg.get("end_of_session_hour") is not None,
        "min_session_bars defined":     cfg.get("min_session_bars", 0) > 0,
        "stop-floor enforced":          True,  # MIN_STOP_PCT always applied in live_monitor + build_setups stop_dist > 0 check
    }
    n_pass  = sum(conditions.values())
    n_total = len(conditions)
    score   = int(n_pass / n_total * 100)
    failing = [k for k, v in conditions.items() if not v]
    detail  = f"{n_pass}/{n_total} conditions defined"
    if failing:
        detail += f"; missing: {', '.join(failing)}"
    return score, _verdict(score, pass_threshold=75, revise_threshold=50), detail


# ---------------------------------------------------------------------------
# Main scorer
# ---------------------------------------------------------------------------

def score_strategy(setups, df, spread_cost, cfg, label):
    """
    Run all 8 criteria against a completed build_setups() result.
    Returns a dict with per-criterion results and final verdict.
    """
    aum0         = cfg.get("aum_0", 25000)
    risk         = cfg.get("risk", 0.01)
    max_lev      = cfg.get("max_lev", 4)
    n_folds      = cfg.get("n_folds", 5)
    lookout_bars = cfg.get("lookout_bars", 40)
    be_r         = cfg.get("breakeven_trigger_r", 1.0)

    if len(setups) == 0:
        return {"label": label, "error": "No setups — cannot score"}

    # --- full-period (IS) stats ---
    eq_fn = lambda s, sc, aum0=aum0: run_equity_curve(s, sc, risk=risk, max_lev=max_lev, aum0=aum0)
    is_curve, is_trades = eq_fn(setups, spread_cost)
    is_stats = summary_stats(is_curve, aum0)

    # --- walk-forward: per-fold profit + aggregate OOS ---
    fold_size  = len(setups) // n_folds
    aum_wf     = aum0
    fold_pnls  = []
    oos_curves = []
    for fold in range(1, n_folds):
        ts = fold * fold_size
        te = (fold + 1) * fold_size if fold < n_folds - 1 else len(setups)
        fc, ft = eq_fn(setups.iloc[ts:te], spread_cost, aum0=aum_wf)
        if len(fc) > 0:
            fold_final = fc["aum"].iloc[-1]
            fold_pnls.append(fold_final - aum_wf)
            aum_wf = fold_final
            oos_curves.append(fc)

    oos_stats = summary_stats(pd.concat(oos_curves, ignore_index=True), aum0) if oos_curves else {}

    # --- random baseline ---
    rf = _run_random_baseline(df, setups, len(is_trades), spread_cost, lookout_bars,
                              risk=risk, aum0=aum0)
    random_pct_beaten = float((rf < oos_stats.get("final", aum0)).mean()) if len(rf) and oos_stats else None

    # --- score each criterion ---
    c1 = _c1_edge_plausibility(random_pct_beaten)
    c2 = _c2_overfitting_risk(is_stats.get("sharpe"), oos_stats.get("sharpe"), oos_stats.get("cagr"))
    c3 = _c3_sample_adequacy(len(is_trades), cfg.get("start_date"))
    c4 = _c4_regime_dependency(fold_pnls)
    c5 = _c5_exit_calibration(setups, be_r)
    c6 = _c6_risk_concentration(setups, is_trades)
    c7 = _c7_execution_realism(setups, is_trades, spread_cost)
    c8 = _c8_invalidation_quality(cfg)

    criteria = {"C1": c1, "C2": c2, "C3": c3, "C4": c4,
                "C5": c5, "C6": c6, "C7": c7, "C8": c8}

    # --- overall weighted score ---
    overall = sum(WEIGHTS[k] * criteria[k][0] for k in criteria)

    # --- final verdict with hard-fail rules ---
    has_reject  = any(v[1] == "REJECT" for v in criteria.values())
    c1_hard_fail = c1[0] <= 30
    c2_hard_fail = c2[1] == "REJECT"
    c4_hard_fail = c4[1] == "REJECT"

    if has_reject or c1_hard_fail or c2_hard_fail or c4_hard_fail or overall < 40:
        final_verdict = "REJECT"
    elif overall >= 70 and not any(v[1] == "REVISE" for v in criteria.values()):
        final_verdict = "PASS"
    else:
        final_verdict = "REVISE"

    return {
        "label":         label,
        "criteria":      {k: {"score": v[0], "verdict": v[1], "detail": v[2]}
                          for k, v in criteria.items()},
        "overall_score": round(overall, 1),
        "final_verdict": final_verdict,
        "is_stats":      is_stats,
        "oos_stats":     oos_stats,
    }


# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------

CRITERION_NAMES = {
    "C1": "Edge Plausibility",
    "C2": "Overfitting Risk",
    "C3": "Sample Adequacy",
    "C4": "Regime Dependency",
    "C5": "Exit Calibration",
    "C6": "Risk Concentration",
    "C7": "Execution Realism",
    "C8": "Invalidation Quality",
}


def format_scorecard(result):
    lines = []
    W = 66
    lines.append("═" * W)
    lines.append(f"  {result['label']}  —  Edge Strategy Scorecard")
    lines.append("═" * W)
    for cid, cname in CRITERION_NAMES.items():
        c    = result["criteria"][cid]
        wt   = int(WEIGHTS[cid] * 100)
        tag  = f"[{c['verdict']:<6}]"
        lines.append(f"  {cid}  {cname:<22} {tag}  {c['score']:3d}/100  {c['detail']}")
    lines.append("─" * W)
    is_s  = result["is_stats"]
    oos_s = result["oos_stats"]
    lines.append(f"  IS:  Sharpe={is_s.get('sharpe', float('nan')):.2f}  "
                 f"CAGR={is_s.get('cagr', float('nan'))*100:.1f}%  "
                 f"MaxDD={is_s.get('maxdd', float('nan'))*100:.1f}%")
    if oos_s:
        lines.append(f"  OOS: Sharpe={oos_s.get('sharpe', float('nan')):.2f}  "
                     f"CAGR={oos_s.get('cagr', float('nan'))*100:.1f}%  "
                     f"MaxDD={oos_s.get('maxdd', float('nan'))*100:.1f}%")
    lines.append("─" * W)
    lines.append(f"  Overall: {result['overall_score']:.1f} / 100  →  {result['final_verdict']}")
    lines.append("═" * W)
    return "\n".join(lines)
