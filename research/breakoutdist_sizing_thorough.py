"""
Thorough comparison: CLOSEBREAK-VOLFILT flat 1% vs dist<20% 2× variable sizing.
Tests: full period, WF OOS, permutation (shuffle dist labels), monthly,
       drawdown analysis, Monte Carlo equity curves, concentration.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)
s['month'] = s['date'].apply(lambda d: (d.year, d.month))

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

THRESH = 0.20; BOOST = 2.0
N_BOOST = (s['brk_dist'] < THRESH).sum()

def sized(df_s, thresh=THRESH, boost=BOOST):
    w = df_s['r'].copy().astype(float)
    w[df_s['brk_dist'] < thresh] *= boost
    return w

def stats(w, nyr=None):
    if nyr is None: nyr = len(w) / 3.5
    m = w.mean(); std = w.std()
    sh = round(m/std*np.sqrt(nyr), 2) if std > 0 else 0
    cum = w.cumsum()
    mdd = round((cum - cum.cummax()).min(), 2)
    ml = 0; cur = 0
    for v in w:
        cur = cur+1 if v<0 else 0; ml = max(ml, cur)
    return {'n': len(w), 'nyr': round(nyr,1), 'exp': round(m,3),
            'sharpe': sh, 'total': round(w.sum(),1), 'mdd': mdd, 'mcl': ml,
            'wr': round(100*(w>0).mean(),1)}

def hdr():
    print(f'  {"Setup":<30}  {"N":>4}  {"N/yr":>5}  {"Win%":>6}  {"Exp R":>7}  {"Sharpe":>7}  {"Total R":>8}  {"MaxDD":>7}  {"MCL":>4}')
    print('  ' + '-'*92)

def row(lbl, w, nyr=None):
    m = stats(w, nyr)
    print(f'  {lbl:<30}  {m["n"]:>4}  {m["nyr"]:>5.1f}  {m["wr"]:>5.1f}%  {m["exp"]:>+7.3f}  '
          f'{m["sharpe"]:>7.2f}  {m["total"]:>+8.1f}R  {m["mdd"]:>+7.2f}R  {m["mcl"]:>4}')
    return m

# ════════════════════════════════════════════════════════════════════
# 1. FULL PERIOD
# ════════════════════════════════════════════════════════════════════
print('=' * 72)
print('1. FULL PERIOD (2023–2026, 3.5 years)')
print('=' * 72)
hdr()
m_flat = row('flat 1%  (CLOSEBREAK-VOLFILT)', s['r'])
m_2x   = row('dist<20% → 2×  (new)',          sized(s))

# ════════════════════════════════════════════════════════════════════
# 2. WALK-FORWARD OOS (5 folds, expanding window)
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('2. WALK-FORWARD OOS — 5 folds (expanding train window)')
print('=' * 72)
print(f'  {"Fold":<6}  {"OOS period":<24}  {"OOS N":>6}  {"Boost N":>7}  {"Flat Exp":>9}  {"2× Exp":>8}  {"2× Sh":>7}  {"2× Beats?"}')
print('  ' + '-'*80)
n = len(s); fold_size = n // 5
oos_flat = []; oos_2x = []
for fold in range(5):
    train_end = (fold+1)*fold_size
    test_s = train_end; test_e = min(test_s+fold_size, n) if fold < 4 else n
    oos = s.iloc[test_s:test_e]
    wf = oos['r']; w2 = sized(oos)
    nb = (oos['brk_dist'] < THRESH).sum()
    nyr = len(oos)/3.5
    sh2 = stats(w2, nyr)['sharpe']
    t0 = str(oos['date'].iloc[0])[:10]; t1 = str(oos['date'].iloc[-1])[:10]
    beat = '✓' if w2.mean() > wf.mean() else '✗'
    print(f'  Fold {fold+1}  {t0}→{t1}  {len(oos):>6}  {nb:>7}  {wf.mean():>+9.3f}R  {w2.mean():>+8.3f}R  {sh2:>7.2f}  {beat}')
    oos_flat.append(wf.mean()); oos_2x.append(w2.mean())

print(f'\n  OOS avg — flat: {np.mean(oos_flat):+.3f}R   2×: {np.mean(oos_2x):+.3f}R   '
      f'Beats flat: {sum(a>b for a,b in zip(oos_2x,oos_flat))}/5')

# ════════════════════════════════════════════════════════════════════
# 3. PERMUTATION TEST — shuffle dist labels, keep outcomes fixed
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('3. PERMUTATION TEST (2000 shuffles)')
print('   Shuffle brk_dist labels across trades — is the dist<20% selection')
print('   actually picking better trades, or just getting lucky?')
print('=' * 72)
np.random.seed(42)
actual_exp = sized(s).mean()
perm_exps = []
dist_vals = s['brk_dist'].values.copy()
for _ in range(2000):
    shuffled = dist_vals.copy(); np.random.shuffle(shuffled)
    s_tmp = s.copy(); s_tmp['brk_dist'] = shuffled
    perm_exps.append(sized(s_tmp).mean())
perm_exps = np.array(perm_exps)
beat = 100*(perm_exps < actual_exp).mean()
z = (actual_exp - perm_exps.mean()) / perm_exps.std()
print(f'  Actual Exp R:        {actual_exp:+.4f}R')
print(f'  Perm mean Exp R:     {perm_exps.mean():+.4f}R')
print(f'  Z-score: {z:.2f}   Beat {beat:.1f}% of permutations   p={1-beat/100:.4f}')
print(f'  {"✓ VALID (≥95%)" if beat >= 95 else "✗ WEAK (<95%)"}')

# ════════════════════════════════════════════════════════════════════
# 4. MONTHLY CONSISTENCY
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('4. MONTHLY CONSISTENCY')
print('=' * 72)
months_flat_pos = 0; months_2x_pos = 0; months_2x_beats = 0; total_months = 0
for mo, g in s.groupby('month'):
    if len(g) == 0: continue
    ef = g['r'].mean(); e2 = sized(g).mean()
    months_flat_pos += (ef > 0); months_2x_pos += (e2 > 0)
    months_2x_beats += (e2 > ef); total_months += 1

print(f'  Total months with trades: {total_months}')
print(f'  Months flat 1% positive:  {months_flat_pos}/{total_months} ({100*months_flat_pos/total_months:.1f}%)')
print(f'  Months 2× positive:       {months_2x_pos}/{total_months}  ({100*months_2x_pos/total_months:.1f}%)')
print(f'  Months 2× beats flat:     {months_2x_beats}/{total_months} ({100*months_2x_beats/total_months:.1f}%)')

# month-by-month detail
print(f'\n  {"Month":<10}  {"N":>3}  {"Boost N":>7}  {"Flat Exp":>10}  {"2× Exp":>9}  Delta')
print('  ' + '-'*52)
for mo, g in s.groupby('month'):
    ef = g['r'].mean(); e2 = sized(g).mean()
    nb = (g['brk_dist'] < THRESH).sum()
    delta = e2 - ef
    flag = ' ←boost helped' if delta > 0.1 else (' ←boost hurt' if delta < -0.1 else '')
    print(f'  {mo[0]}-{mo[1]:02d}      {len(g):>3}  {nb:>7}  {ef:>+10.3f}R  {e2:>+9.3f}R  {delta:>+6.3f}{flag}')

# ════════════════════════════════════════════════════════════════════
# 5. DRAWDOWN ANALYSIS
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('5. DRAWDOWN ANALYSIS')
print('=' * 72)
for lbl, w in [('flat 1%', s['r']), ('dist<20% 2×', sized(s))]:
    cum = w.cumsum().values
    peak = np.maximum.accumulate(cum)
    dd = cum - peak
    # find worst drawdown start/end
    trough_idx = dd.argmin()
    peak_idx = np.argmax(cum[:trough_idx+1]) if trough_idx > 0 else 0
    # recovery: first time cum exceeds peak_val after trough
    peak_val = cum[peak_idx]
    rec_idx = next((i for i in range(trough_idx, len(cum)) if cum[i] >= peak_val), None)
    print(f'\n  {lbl}:')
    print(f'    Max drawdown: {dd.min():.2f}R  '
          f'(trade #{peak_idx+1} → #{trough_idx+1}  '
          f'= {trough_idx-peak_idx} trades in DD)')
    print(f'    Recovery: {"trade #" + str(rec_idx+1) if rec_idx else "not yet recovered (still in sample)"}')
    # all drawdowns >1R
    in_dd = False; dd_start = 0; pk = 0; dds = []
    for i, v in enumerate(cum):
        if v > pk: pk = v; in_dd = False
        elif pk - v > 1.0 and not in_dd: in_dd = True; dd_start = i
        if in_dd and v >= pk: in_dd = False; dds.append(pk-min(cum[dd_start:i+1]))
    if in_dd: dds.append(pk - min(cum[dd_start:]))
    print(f'    DD episodes >1R: {len(dds)}  depths: {[round(d,2) for d in sorted(dds, reverse=True)[:5]]}')

# ════════════════════════════════════════════════════════════════════
# 6. CONCENTRATION CHECK
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('6. CONCENTRATION CHECK')
print('=' * 72)
for lbl, w in [('flat 1%', s['r']), ('dist<20% 2×', sized(s))]:
    total = w.sum()
    sorted_w = w.sort_values(ascending=False)
    print(f'\n  {lbl}  (total={total:.1f}R):')
    for n_top in [10, 20, 50]:
        top_sum = sorted_w.head(n_top).sum()
        pct = 100*top_sum/total
        # flip: remove top N, is total still positive?
        rest = total - top_sum
        flag = '  ← FRAGILE' if rest < 0 else ''
        print(f'    Top {n_top:>3} trades = {top_sum:.1f}R ({pct:.1f}% of total), rest={rest:.1f}R{flag}')

# ════════════════════════════════════════════════════════════════════
# 7. MONTE CARLO
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('7. MONTE CARLO (1000 equity paths, resample with replacement)')
print('=' * 72)
np.random.seed(42)
r_flat = s['r'].values
r_2x   = sized(s).values
for lbl, r in [('flat 1%', r_flat), ('dist<20% 2×', r_2x)]:
    finals = []; mdds = []
    for _ in range(1000):
        samp = np.random.choice(r, len(r), replace=True)
        cum  = np.cumsum(samp)
        finals.append(cum[-1])
        mdds.append((cum - np.maximum.accumulate(cum)).min())
    finals = np.array(finals); mdds = np.array(mdds)
    print(f'\n  {lbl}:')
    print(f'    Final equity p5={np.percentile(finals,5):.1f}R  p25={np.percentile(finals,25):.1f}R  '
          f'p50={np.percentile(finals,50):.1f}R  p75={np.percentile(finals,75):.1f}R  p95={np.percentile(finals,95):.1f}R')
    print(f'    MaxDD        p5={np.percentile(mdds,5):.1f}R   p25={np.percentile(mdds,25):.1f}R  '
          f'p50={np.percentile(mdds,50):.1f}R  p75={np.percentile(mdds,75):.1f}R  p95={np.percentile(mdds,95):.1f}R')
    print(f'    Paths ending positive: {100*(finals>0).mean():.1f}%   Paths with MDD < -10R: {100*(mdds<-10).mean():.1f}%')

# ════════════════════════════════════════════════════════════════════
# 8. YEAR-BY-YEAR DETAILED
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('8. YEAR-BY-YEAR DETAILED')
print('=' * 72)
print(f'  {"Year":<6}  {"N":>4}  {"Boost N":>7}  {"Flat Win%":>10}  {"Flat Exp":>10}  {"2× Win%":>9}  {"2× Exp":>8}  {"Δ Exp":>7}')
print('  ' + '-'*72)
for yr, g in s.groupby('year'):
    g = g.copy()
    wf = g['r']; w2 = sized(g)
    nb = (g['brk_dist'] < THRESH).sum()
    print(f'  {yr:<6}  {len(g):>4}  {nb:>7}  '
          f'{100*(wf>0).mean():>9.1f}%  {wf.mean():>+10.3f}R  '
          f'{100*(w2>0).mean():>8.1f}%  {w2.mean():>+8.3f}R  {w2.mean()-wf.mean():>+7.3f}R')

# ════════════════════════════════════════════════════════════════════
# VERDICT
# ════════════════════════════════════════════════════════════════════
print('\n' + '=' * 72)
print('VERDICT')
print('=' * 72)
print(f'  Strategy:     CLOSEBREAK-VOLFILT-M30  dist<{int(THRESH*100)}% → {BOOST}× sizing')
print(f'  Full Sharpe:  {m_flat["sharpe"]} (flat) → {m_2x["sharpe"]} (2×)')
print(f'  Total R gain: +{m_2x["total"]-m_flat["total"]:.1f}R over 3.5 years (+{100*(m_2x["total"]/m_flat["total"]-1):.0f}%)')
print(f'  MaxDD change: {m_flat["mdd"]}R → {m_2x["mdd"]}R')
print(f'  Permutation:  Z={z:.2f}, beat {beat:.1f}%  {"✓" if beat>=95 else "✗"}')
print(f'  WF OOS:       {sum(a>b for a,b in zip(oos_2x,oos_flat))}/5 folds beat flat')
print(f'  Monthly:      {months_2x_beats}/{total_months} months 2× beats flat ({100*months_2x_beats/total_months:.1f}%)')
