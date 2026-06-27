"""
Walk-forward validation: dist<20% → 2× risk boost on CLOSEBREAK-VOLFILT.
5-fold OOS, random baseline comparison, year-by-year breakdown.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

# compute breakout close distance
df2 = df.copy(); df2['_hour'] = df2.index.hour
brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    if b1['close'] > ob['high']:
        dist = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        dist = (ob['low'] - b1['close']) / or_range
    else:
        dist = 0.0
    brk_dist[pd.Timestamp(day)] = dist

s['day_ts'] = s['date'].apply(pd.Timestamp)
s['brk_dist'] = s['day_ts'].map(brk_dist)
s = s.dropna(subset=['brk_dist']).reset_index(drop=True)

THRESH = 0.20
BOOST  = 2.0

def apply_sizing(df_s):
    w = df_s['r'].copy().astype(float)
    w[df_s['brk_dist'] < THRESH] *= BOOST
    return w

def sharpe(r_series, nyr):
    m = r_series.mean(); std = r_series.std()
    return round((m / std * np.sqrt(nyr)), 2) if std > 0 else 0

def maxdd(r_series):
    cum = r_series.cumsum()
    return round((cum - cum.cummax()).min(), 2)

def mcl(r_series):
    ml = 0; cur = 0
    for v in r_series:
        cur = cur+1 if v < 0 else 0; ml = max(ml, cur)
    return ml

# ── full period ────────────────────────────────────────────────────
w_all   = apply_sizing(s)
w_flat  = s['r'].copy()
nyr_all = len(s) / 3.5

print('=== FULL PERIOD COMPARISON ===')
print(f'  {"Setup":<30}  {"N":>4}  {"N/yr":>5}  {"Exp R":>7}  {"Sharpe":>7}  {"Total R":>8}  {"MaxDD":>7}  {"MCL":>4}')
print('  ' + '-'*80)
for lbl, w in [('flat 1% (baseline)', w_flat), (f'dist<{int(THRESH*100)}% → {BOOST}×', w_all)]:
    print(f'  {lbl:<30}  {len(w):>4}  {nyr_all:>5.1f}  {w.mean():>+7.3f}  '
          f'{sharpe(w, nyr_all):>7.2f}  {w.sum():>+8.1f}R  {maxdd(w):>+7.2f}R  {mcl(w):>4}')

# ── walk-forward 5-fold OOS ────────────────────────────────────────
print('\n=== WALK-FORWARD OOS (5 folds) ===')
print('  Training on first 60% of each fold, testing on remaining 40%')
print(f'  {"Fold":<8}  {"Train dates":<26}  {"OOS dates":<26}  {"OOS N":>6}  {"Exp R (flat)":>13}  {"Exp R (2×)":>11}  {"Sharpe (2×)":>12}')
print('  ' + '-'*108)

n = len(s)
fold_size = n // 5
oos_rows = []
for fold in range(5):
    train_end = (fold + 1) * fold_size
    test_start = train_end
    test_end   = min(test_start + fold_size, n) if fold < 4 else n

    train = s.iloc[:train_end]
    oos   = s.iloc[test_start:test_end]

    # in this scheme the threshold is fixed (0.20) — no parameter to fit in train
    # walk-forward just validates that OOS trades perform as expected
    w_oos_flat = oos['r']
    w_oos_2x   = apply_sizing(oos)
    nyr_oos    = len(oos) / 3.5

    t0 = str(oos['date'].iloc[0])[:10]; t1 = str(oos['date'].iloc[-1])[:10]
    tr0 = str(train['date'].iloc[0])[:10]; tr1 = str(train['date'].iloc[-1])[:10]

    n_boosted = (oos['brk_dist'] < THRESH).sum()
    sh2 = sharpe(w_oos_2x, nyr_oos)

    print(f'  Fold {fold+1:<3}  {tr0}→{tr1}  {t0}→{t1}  '
          f'{len(oos):>6}  {w_oos_flat.mean():>+11.3f}R  {w_oos_2x.mean():>+9.3f}R  {sh2:>12.2f}  [{n_boosted} boosted]')
    oos_rows.append({'exp_flat': w_oos_flat.mean(), 'exp_2x': w_oos_2x.mean(),
                     'sh': sh2, 'n': len(oos), 'n_boost': n_boosted})

print(f'\n  OOS avg exp (flat):  {np.mean([r["exp_flat"] for r in oos_rows]):+.3f}R')
print(f'  OOS avg exp (2×):    {np.mean([r["exp_2x"]   for r in oos_rows]):+.3f}R')
print(f'  OOS avg Sharpe (2×): {np.mean([r["sh"]       for r in oos_rows]):+.2f}')
print(f'  Folds where 2× beats flat: {sum(r["exp_2x"] > r["exp_flat"] for r in oos_rows)}/5')

# ── random baseline: is the sizing adding value vs random boost? ───
print('\n=== RANDOM BASELINE (500 sims) ===')
print('  Q: does boosting dist<20% trades beat randomly boosting the same number of trades?')
np.random.seed(42)
n_boost_actual = (s['brk_dist'] < THRESH).sum()
actual_exp = apply_sizing(s).mean()
rand_exps = []
for _ in range(500):
    rand_idx = np.random.choice(len(s), n_boost_actual, replace=False)
    w = s['r'].copy().astype(float)
    w.iloc[rand_idx] *= BOOST
    rand_exps.append(w.mean())
rand_exps = np.array(rand_exps)
beat_pct = 100 * (rand_exps < actual_exp).mean()
z = (actual_exp - rand_exps.mean()) / rand_exps.std()
print(f'  Actual Exp R with dist<20% boost:  {actual_exp:+.4f}R')
print(f'  Random boost mean Exp R:           {rand_exps.mean():+.4f}R')
print(f'  Z-score: {z:.2f}   Beat {beat_pct:.1f}% of random simulations')
print(f'  {"✓ VALID" if beat_pct >= 95 else "✗ WEAK — does not beat 95% random threshold"}')

# ── year-by-year ───────────────────────────────────────────────────
print('\n=== YEAR-BY-YEAR ===')
print(f'  {"Year":<6}  {"N":>4}  {"N boost":>8}  {"Exp flat":>10}  {"Exp 2×":>9}  {"Δ Exp":>8}  {"Sharpe 2×":>10}')
print('  ' + '-'*60)
for yr, g in s.groupby('year'):
    g = g.copy()
    wf = g['r']
    w2 = apply_sizing(g)
    nb = (g['brk_dist'] < THRESH).sum()
    nyr = len(g) / 3.5
    sh2 = sharpe(w2, nyr)
    delta = w2.mean() - wf.mean()
    print(f'  {yr:<6}  {len(g):>4}  {nb:>8}  {wf.mean():>+10.3f}R  {w2.mean():>+9.3f}R  {delta:>+8.3f}R  {sh2:>10.2f}')

# ── what the boosted trades look like ─────────────────────────────
print('\n=== BOOSTED TRADE PROFILE (dist<20%) ===')
boosted  = s[s['brk_dist'] < THRESH]
normal   = s[s['brk_dist'] >= THRESH]
print(f'  Boosted trades:  N={len(boosted)}, Win%={100*(boosted["r"]>0).mean():.1f}%, '
      f'Exp={boosted["r"].mean():+.3f}R, avg dist={boosted["brk_dist"].mean()*100:.1f}%')
print(f'  Normal trades:   N={len(normal)},  Win%={100*(normal["r"]>0).mean():.1f}%, '
      f'Exp={normal["r"].mean():+.3f}R, avg dist={normal["brk_dist"].mean()*100:.1f}%')
print(f'\n  Boosted win outcomes:')
for bucket, lo, hi in [('big win >2R', 2, 99), ('win 1-2R', 1, 2), ('win 0-1R', 0, 1),
                        ('loss 0-1R', -1, 0), ('loss >1R', -99, -1)]:
    nb = ((boosted['r'] > lo) & (boosted['r'] <= hi)).sum() if lo >= 0 else \
         ((boosted['r'] >= lo) & (boosted['r'] < hi)).sum()
    nn = ((normal['r'] > lo) & (normal['r'] <= hi)).sum() if lo >= 0 else \
         ((normal['r'] >= lo) & (normal['r'] < hi)).sum()
    print(f'    {bucket:<15}: boosted {nb:>3} ({100*nb/len(boosted):>4.1f}%)  normal {nn:>3} ({100*nn/len(normal):>4.1f}%)')
