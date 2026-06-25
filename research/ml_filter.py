"""
XGBoost ML filter on ORB setups — walk-forward, sweeps confidence thresholds.
Consolidates: ustec_walkforward_ml.py + ustec_orb_ml_mt5.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from orb.core import load_mt5_data, summary_stats

SYMBOL          = "USTEC"
TIMEFRAME       = "M5"
START_DATE      = None
RISK            = 0.01
MAX_LEV         = 4
AUM_0           = 25000
COMMISSION      = 0.0005
N_FOLDS         = 5
PRIMARY_PCT     = 70
SWEEP_PCTS      = [50, 60, 70, 80, 90]
N_SIMULATIONS   = 200
FEATURES        = ["side", "or_range_usd", "or_range_vs_atr", "or_volume",
                   "weekday", "atr_20", "trend_distance", "overnight_gap"]


def _build_ml_setups(df, spread_cost):
    from orb.core import detect_session_hour
    session_hour = detect_session_hour(df)
    print(f"Session open hour: {session_hour}:00")

    daily = df.groupby(df.index.date).agg(
        d_open=("open", "first"), d_high=("high", "max"),
        d_low=("low", "min"),    d_close=("close", "last")
    ).sort_index()
    daily["prev_close"]      = daily["d_close"].shift(1)
    daily["tr"]              = np.maximum(daily["d_high"] - daily["d_low"],
                               np.maximum(abs(daily["d_high"] - daily["prev_close"]),
                                          abs(daily["d_low"]  - daily["prev_close"])))
    daily["atr_20"]          = daily["tr"].rolling(20).mean().shift(1)
    daily["ma_20"]           = daily["d_close"].rolling(20).mean().shift(1)
    daily["trend_distance"]  = (daily["prev_close"] - daily["ma_20"]) / daily["ma_20"]
    daily["overnight_gap"]   = (daily["d_open"] - daily["prev_close"]) / daily["prev_close"]
    daily_feats = daily[["atr_20", "trend_distance", "overnight_gap"]]

    df = df.copy()
    df["_hour"] = df.index.hour
    df["_date"] = df.index.date

    records = []
    for day, day_df in df.groupby("_date"):
        day_df = day_df.sort_index()
        session = day_df[day_df["_hour"] >= session_hour]
        if len(session) < 36:
            continue
        or_bar   = session.iloc[0]
        or_open  = or_bar["open"];  or_close = or_bar["close"]
        or_high  = session.iloc[0]["high"]; or_low = session.iloc[0]["low"]
        or_range = or_high - or_low
        if or_range == 0 or pd.isna(or_range):
            continue
        if or_close > or_open:
            side, stop = 1, or_low
        elif or_close < or_open:
            side, stop = -1, or_high
        else:
            continue
        rest = session.iloc[1:]
        if len(rest) < 24:
            continue
        entry     = rest.iloc[0]["open"]
        stop_dist = abs(entry - stop)
        if stop_dist == 0:
            continue
        exit_p = rest.iloc[-1]["close"]
        for _, bar in rest.iloc[1:].iterrows():
            if side == 1 and bar["low"] <= stop:
                exit_p = stop; break
            elif side == -1 and bar["high"] >= stop:
                exit_p = stop; break
        raw_pnl = side * (exit_p - entry) - COMMISSION * 2 - spread_cost
        records.append({
            "date": day, "side": side, "entry": entry, "stop_dist": stop_dist,
            "or_range_usd": or_range, "or_volume": or_bar["volume"],
            "weekday": pd.Timestamp(day).weekday(), "raw_pnl_per_unit": raw_pnl,
            "label": int(raw_pnl > 0),
        })

    out = pd.DataFrame(records).merge(daily_feats, left_on="date", right_index=True, how="left")
    out["or_range_vs_atr"] = out["or_range_usd"] / out["atr_20"]
    return out.dropna().reset_index(drop=True)


def _run_random_baseline(fold_test_data, n_per_fold, n_sims=N_SIMULATIONS):
    rng = np.random.default_rng(42)
    finals = []
    for _ in range(n_sims):
        aum = AUM_0
        for fd, n in zip(fold_test_data, n_per_fold):
            test = fd["test"]
            idx  = rng.choice(len(test), size=min(n, len(test)), replace=False)
            for i in sorted(idx):
                row = test.iloc[i]
                shares = np.floor(min(aum * RISK / row["stop_dist"], MAX_LEV * aum / row["entry"]))
                if shares > 0:
                    aum += shares * row["raw_pnl_per_unit"]
        finals.append(aum)
    return np.array(finals)


if __name__ == "__main__":
    df, spread = load_mt5_data(SYMBOL, TIMEFRAME, START_DATE)
    setups = _build_ml_setups(df, spread)
    print(f"Total setups: {len(setups)}  Base win rate: {setups['label'].mean():.2%}")

    fold_size   = len(setups) // N_FOLDS
    aum_rule = aum_ml = AUM_0
    rule_curve, ml_curve, ml_pnls = [], [], []
    ml_taken = ml_skipped = 0
    fold_data, fold_imps = [], []

    for fold in range(1, N_FOLDS):
        train_end = fold * fold_size
        test_end  = (fold + 1) * fold_size if fold < N_FOLDS - 1 else len(setups)
        train, test = setups.iloc[:train_end], setups.iloc[train_end:test_end]
        if len(train) < 10 or len(test) == 0:
            continue

        model = XGBClassifier(n_estimators=50, max_depth=3, learning_rate=0.1)
        model.fit(train[FEATURES], train["label"])
        proba    = model.predict_proba(test[FEATURES])[:, 1]
        cutoff   = np.percentile(proba, PRIMARY_PCT)
        fold_imps.append(model.feature_importances_)
        print(f"Fold {fold}: prob range {proba.min():.3f}-{proba.max():.3f}, cutoff={cutoff:.3f}")

        for i, (_, row) in enumerate(test.iterrows()):
            shares = np.floor(min(aum_rule * RISK / row["stop_dist"], MAX_LEV * aum_rule / row["entry"]))
            if shares > 0:
                aum_rule += shares * row["raw_pnl_per_unit"]
            rule_curve.append({"date": row["date"], "aum": aum_rule})

            if proba[i] > cutoff:
                ml_taken += 1
                shares = np.floor(min(aum_ml * RISK / row["stop_dist"], MAX_LEV * aum_ml / row["entry"]))
                pnl = 0.0
                if shares > 0:
                    pnl = shares * row["raw_pnl_per_unit"]
                    aum_ml += pnl
                ml_pnls.append(pnl)
            else:
                ml_skipped += 1
            ml_curve.append({"date": row["date"], "aum": aum_ml})

        fold_data.append({"test": test.reset_index(drop=True), "test_proba": proba})

    def _summarize(curve, name):
        df_c = pd.DataFrame(curve)
        s = summary_stats(df_c, AUM_0)
        print(f"\n--- {name} ---")
        print(f"Final=${s['final']:,.2f}  CAGR={s['cagr']*100:.2f}%  Sharpe={s['sharpe']:.3f}  MaxDD={s['maxdd']*100:.2f}%")

    _summarize(rule_curve, "Rule-only baseline")
    _summarize(ml_curve,   f"ML-filtered (top {100-PRIMARY_PCT}% confidence)")
    print(f"\nML took {ml_taken}, skipped {ml_skipped}")

    n_per_fold = [int((fd["test_proba"] > np.percentile(fd["test_proba"], PRIMARY_PCT)).sum()) for fd in fold_data]
    rf = _run_random_baseline(fold_data, n_per_fold)
    ml_final = pd.DataFrame(ml_curve)["aum"].iloc[-1]
    print(f"Random baseline: mean=${rf.mean():,.2f}  ML beat {(rf < ml_final).mean()*100:.1f}% of sims")

    print(f"\n--- Threshold sweep ---")
    print(f"{'Top%':>6} {'Trades':>7} {'Final':>12} {'CAGR':>7} {'Sharpe':>7} {'Beat%':>7}")
    for pct in SWEEP_PCTS:
        aum_s = AUM_0; sc = []; ns = []
        for fd in fold_data:
            cut = np.percentile(fd["test_proba"], pct)
            sel = fd["test_proba"] > cut
            ns.append(int(sel.sum()))
            for i, (_, row) in enumerate(fd["test"].iterrows()):
                if sel[i]:
                    sh = np.floor(min(aum_s * RISK / row["stop_dist"], MAX_LEV * aum_s / row["entry"]))
                    if sh > 0:
                        aum_s += sh * row["raw_pnl_per_unit"]
                sc.append({"date": row["date"], "aum": aum_s})
        s = summary_stats(pd.DataFrame(sc), AUM_0)
        rf2 = _run_random_baseline(fold_data, ns)
        beat = (rf2 < s["final"]).mean() * 100
        print(f"{100-pct:>5}% {sum(ns):>7} ${s['final']:>10,.0f} {s['cagr']*100:>6.1f}% {s['sharpe']:>7.3f} {beat:>6.1f}%")

    if fold_imps:
        avg_imp = np.mean(fold_imps, axis=0)
        print("\nAvg feature importances:")
        for f, v in sorted(zip(FEATURES, avg_imp), key=lambda x: -x[1]):
            print(f"  {f}: {v:.3f}")
