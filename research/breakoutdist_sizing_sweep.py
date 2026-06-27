"""
Variable position sizing sweep: CLOSEBREAK-VOLFILT base at 1% risk,
boost to N% when breakout dist < threshold.

Compares flat 1%, flat 2%, and every combo of threshold × boost size.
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

# compute breakout close distance for each trade
df2 = df.copy()
df2['_hour'] = df2.index.hour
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
s = s.dropna(subset=['brk_dist'])

def metrics(weighted_r, label=''):
    wr = weighted_r
    n = len(wr)
    mean = wr.mean()
    std  = wr.std()
    nyr  = n / 3.5
    sharpe = (mean / std * np.sqrt(nyr)) if std > 0 else 0
    total = wr.sum()
    # max drawdown on cumulative R
    cum = wr.cumsum()
    mdd = (cum - cum.cummax()).min()
    mcl = 0; cur = 0
    for v in wr:
        cur = cur+1 if v < 0 else 0; mcl = max(mcl, cur)
    return {'label': label, 'n': n, 'nyr': round(nyr,1),
            'mean': round(mean,3), 'sharpe': round(sharpe,2),
            'total': round(total,1), 'mdd': round(mdd,2), 'mcl': mcl}

# ── baselines ──────────────────────────────────────────────────────
flat1 = metrics(s['r'] * 1.0, 'flat 1% (baseline)')
flat2 = metrics(s['r'] * 2.0, 'flat 2%')

print('=== BREAKOUT DIST × BOOST SIZE SWEEP ===')
print('Variable sizing: trades with dist < threshold get boost%, rest stay at 1%\n')

thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
boosts     = [1.5, 2.0, 2.5, 3.0]

# header
print(f'  {"Label":<40} {"N":>4} {"N/yr":>5} {"Exp R":>7} {"Sharpe":>7} {"Total R":>8} {"MaxDD":>7} {"MCL":>4}')
print('  ' + '-'*88)

def print_row(m):
    print(f'  {m["label"]:<40} {m["n"]:>4} {m["nyr"]:>5.1f} {m["mean"]:>+7.3f} '
          f'{m["sharpe"]:>7.2f} {m["total"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}')

print_row(flat1)
print_row(flat2)
print()

best_sharpe = flat1['sharpe']
best_label  = flat1['label']

for boost in boosts:
    print(f'  --- boost = {boost}× risk ---')
    for thresh in thresholds:
        mask = s['brk_dist'] < thresh
        n_boost = mask.sum()
        n_norm  = (~mask).sum()
        weighted = s['r'].copy().astype(float)
        weighted[mask]  *= boost
        weighted[~mask] *= 1.0
        lbl = f'dist<{int(thresh*100)}% → {boost}×  [{n_boost} trades boosted]'
        m = metrics(weighted, lbl)
        print_row(m)
        if m['sharpe'] > best_sharpe:
            best_sharpe = m['sharpe']
            best_label  = m['label']
    print()

print(f'\n  Best by Sharpe: {best_label}  (Sharpe={best_sharpe:.2f})')

# ── year-by-year for 2× boost at key thresholds ──────────────────
print('\n=== YEAR-BY-YEAR: flat 1% vs best dist thresholds at 2× boost ===')
print(f'  {"Year":<6}  {"flat 1%":>10}  {"dist<10% 2×":>12}  {"dist<20% 2×":>12}  {"dist<30% 2×":>12}')
print('  ' + '-'*58)
for yr in sorted(s['year'].unique()):
    g = s[s['year']==yr]
    def yr_exp(thresh, boost):
        mask = g['brk_dist'] < thresh
        w = g['r'].copy().astype(float)
        w[mask] *= boost; w[~mask] *= 1.0
        return w.mean(), len(g)
    e0 = g['r'].mean()
    e1, _ = yr_exp(0.10, 2.0)
    e2, _ = yr_exp(0.20, 2.0)
    e3, _ = yr_exp(0.30, 2.0)
    n  = len(g)
    print(f'  {yr:<6}  {e0:>+8.3f}R/{n:<3}  {e1:>+10.3f}R  {e2:>+10.3f}R  {e3:>+10.3f}R')

# ── how many trades get boosted per threshold ─────────────────────
print('\n=== BOOST COVERAGE: how many trades qualify per threshold ===')
print(f'  {"Threshold":<20}  {"N boosted":>10}  {"N/yr boosted":>13}  {"% of total":>11}  {"Avg dist of boosted":>20}')
print('  ' + '-'*78)
for thresh in thresholds:
    g = s[s['brk_dist'] < thresh]
    print(f'  dist < {int(thresh*100):>3}% of OR       {len(g):>10}  {len(g)/3.5:>12.1f}  {100*len(g)/len(s):>10.1f}%  {g["brk_dist"].mean()*100:>18.1f}%')
