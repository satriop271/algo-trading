"""
Sweep all V2 filters as continuous variables to find potential 3× sizing triggers.
Spread-aware: USTEC spread ~1.7pts, stop = OR_edge ± 35%×OR_range.

For each filter, checks:
  1. Full trade quality distribution across filter value buckets
  2. Quality within the dist<20% (2× tier) specifically
  3. Whether it clears 95% permutation threshold for 3× sizing
  4. Spread safety (stop_dist / spread at that tier)

Filters examined:
  A. OR body ratio  (floor: ≥0.20)
  B. Vol ratio      (ceiling: <2.0×)
  C. OR range       (floor: ≥40pts, spread-aware)
  D. Composite score: body × (1/vol_ratio) × or_range_norm
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

SPREAD = 1.7   # USTEC typical spread in points

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

df2 = df.copy(); df2['_hour'] = df2.index.hour
_or_vol = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
_or_vol.index = pd.to_datetime(_or_vol.index)
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

brk_dist = {}; body_ratios = {}; or_ranges = {}; or_vol_ratios = {}; stop_dists = {}

for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)

    body_ratios[day_ts]  = abs(ob['close'] - ob['open']) / or_range
    or_ranges[day_ts]    = or_range
    stop_dists[day_ts]   = 0.35 * or_range   # fractional stop distance

    if b1['close'] > ob['high']:
        brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:
        brk_dist[day_ts] = 0.0

s['day_ts']    = s['date'].apply(pd.Timestamp)
s['brk_dist']  = s['day_ts'].map(brk_dist)
s['body_ratio']= s['day_ts'].map(body_ratios)
s['or_range']  = s['day_ts'].map(or_ranges)
s['vol_ratio'] = s['day_ts'].map(_vol_ratio.to_dict())
s['stop_dist_est'] = s['day_ts'].map(stop_dists)
s['spread_pct']= SPREAD / s['stop_dist_est'] * 100   # spread as % of stop
s = s.dropna(subset=['brk_dist','body_ratio','or_range','vol_ratio']).reset_index(drop=True)

d20 = s[s['brk_dist'] < 0.20]   # current 2× tier

def apply_v2(df_s):
    w = df_s['r'].copy().astype(float)
    w[df_s['brk_dist'] < 0.20] *= 2.0
    return w

def apply_v3(df_s, flag, boost3=3.0):
    w = df_s['r'].copy().astype(float)
    t3 = (df_s['brk_dist'] < 0.20) & flag
    t2 = (df_s['brk_dist'] < 0.20) & ~flag
    w[t3] *= boost3; w[t2] *= 2.0
    return w

def perm(df_s, flag, n=2000):
    actual = apply_v3(df_s, flag).mean()
    fv = flag.values.copy()
    np.random.seed(42)
    ps = []
    for _ in range(n):
        sh = fv.copy(); np.random.shuffle(sh)
        tmp = df_s.copy(); tmp['_f'] = sh
        ps.append(apply_v3(tmp, tmp['_f']).mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    return beat, z

def bucket_quality(series, bins, labels, df_s=None, title=''):
    if df_s is None: df_s = s
    print(f'\n  {title}')
    print(f'  {"Bucket":<22} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>8} '
          f'{"Stop dist":>10} {"Spread%":>9} {"Total R":>8}')
    print('  '+'-'*78)
    for i, (lo, hi) in enumerate(bins):
        g = df_s[(series>=lo)&(series<hi)]
        if len(g) == 0: continue
        stop = g['stop_dist_est'].mean()
        sp   = SPREAD/stop*100
        flag = (series>=lo)&(series<hi) & (df_s.index.isin(df_s.index))
        print(f'  {labels[i]:<22} {len(g):>4} {len(g)/3.5:>5.1f} '
              f'{100*(g["r"]>0).mean():>5.1f}% {g["r"].mean():>+8.3f}R '
              f'{stop:>9.1f}pts {sp:>8.1f}% {g["r"].sum():>+8.1f}R')

def v3_sweep(flag_series, flag_label, thresholds, direction='above'):
    """direction='above': flag=series>thresh; 'below': flag=series<thresh"""
    print(f'\n  V3 sweep ({flag_label}):')
    print(f'  {"Threshold":<28} {"N3x":>5} {"N3x/yr":>7} {"V3 Exp":>8} '
          f'{"V3 Sharpe":>10} {"Total R":>8} {"MaxDD":>7} {"Perm Beat%":>11} {"Z":>6}')
    print('  '+'-'*92)
    best = None
    for thresh in thresholds:
        flag = (flag_series > thresh) if direction=='above' else (flag_series < thresh)
        n3 = ((s['brk_dist']<0.20) & flag).sum()
        if n3 < 5: continue
        w3 = apply_v3(s, flag)
        nyr = len(s)/3.5
        m = w3.mean(); std = w3.std()
        sh = round(m/std*np.sqrt(nyr),2) if std>0 else 0
        cum = w3.cumsum(); mdd = round((cum-cum.cummax()).min(),2)
        tot = round(w3.sum(),1)
        beat, z = perm(s, flag)
        flag_str = '✓' if beat>=95 else ('~' if beat>=85 else '✗')
        print(f'  {direction}>{thresh:<22} {n3:>5} {n3/3.5:>7.1f} {m:>+8.3f}R '
              f'{sh:>10.2f} {tot:>+8.1f}R {mdd:>+7.2f}R {beat:>10.1f}% {z:>6.2f} {flag_str}')
        if best is None or beat > best[0]:
            best = (beat, z, thresh, n3)
    return best

print('='*72)
print(f'V2 FILTER SIZING SWEEP  |  SPREAD={SPREAD}pts  |  N={len(s)} trades')
print('Baseline: flat 1% → Exp=+0.512R  |  V2 (dist<20%→2×) → Exp=+0.774R')
print('='*72)

# ════════════════════════════════════════════════════════════════════
# A. OR BODY RATIO
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('A. OR BODY RATIO  (current filter: ≥0.20)')
print('   Measures: how strong/directional the OR bar was')
print('   Spread note: body ratio independent of stop size, not spread-sensitive')
print('='*72)

bucket_quality(s['body_ratio'],
    [(0.20,0.30),(0.30,0.40),(0.40,0.55),(0.55,0.70),(0.70,1.01)],
    ['0.20–0.30 (weak body)','0.30–0.40','0.40–0.55','0.55–0.70','0.70–1.0 (strong body)'],
    title='All trades by body ratio:')

bucket_quality(d20['body_ratio'],
    [(0.20,0.30),(0.30,0.40),(0.40,0.55),(0.55,0.70),(0.70,1.01)],
    ['0.20–0.30','0.30–0.40','0.40–0.55','0.55–0.70','0.70–1.0'],
    df_s=d20, title='Within dist<20% (2× tier) by body ratio:')

best_a = v3_sweep(s['body_ratio'], 'body_ratio', [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60], 'above')

# ════════════════════════════════════════════════════════════════════
# B. VOL RATIO
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('B. VOL RATIO  (current filter: <2.0×)')
print('   Measures: how quiet/noisy the OR bar was vs recent history')
print('   Spread note: vol ratio independent of stop size')
print('='*72)

bucket_quality(s['vol_ratio'],
    [(0,0.60),(0.60,0.80),(0.80,1.00),(1.00,1.30),(1.30,1.60),(1.60,2.01)],
    ['<0.6× (very quiet)','0.6–0.8×','0.8–1.0×','1.0–1.3×','1.3–1.6×','1.6–2.0×'],
    title='All trades by vol ratio:')

bucket_quality(d20['vol_ratio'],
    [(0,0.60),(0.60,0.80),(0.80,1.00),(1.00,1.30),(1.30,1.60),(1.60,2.01)],
    ['<0.6×','0.6–0.8×','0.8–1.0×','1.0–1.3×','1.3–1.6×','1.6–2.0×'],
    df_s=d20, title='Within dist<20% (2× tier) by vol ratio:')

best_b = v3_sweep(s['vol_ratio'], 'vol_ratio', [1.20, 1.30, 1.40, 1.50, 1.60, 1.70], 'above')
print('  (also testing LOWER vol as boost trigger — quieter = cleaner?)')
best_b2 = v3_sweep(s['vol_ratio'], 'vol_ratio_low', [0.50, 0.60, 0.70, 0.80, 0.90, 1.00], 'below')

# ════════════════════════════════════════════════════════════════════
# C. OR RANGE (spread-aware)
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('C. OR RANGE  (current filter: ≥40pts)')
print(f'   Stop = 35% × OR_range. At 40pts → stop=14pts → spread={SPREAD/14*100:.1f}% of stop')
print(f'   At 60pts → stop=21pts → spread={SPREAD/21*100:.1f}%  |  '
      f'At 80pts → stop=28pts → spread={SPREAD/28*100:.1f}%')
print('   Spread note: LARGER OR range = larger stop = less spread noise = safer boost')
print('='*72)

bucket_quality(s['or_range'],
    [(40,55),(55,70),(70,85),(85,100),(100,130),(130,999)],
    ['40–55pts','55–70pts','70–85pts','85–100pts','100–130pts','>130pts'],
    title='All trades by OR range:')

bucket_quality(d20['or_range'],
    [(40,55),(55,70),(70,85),(85,100),(100,130),(130,999)],
    ['40–55pts','55–70pts','70–85pts','85–100pts','100–130pts','>130pts'],
    df_s=d20, title='Within dist<20% (2× tier) by OR range:')

best_c = v3_sweep(s['or_range'], 'or_range', [55, 60, 65, 70, 75, 80, 90, 100], 'above')

# ════════════════════════════════════════════════════════════════════
# D. COMPOSITE SCORE
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('D. COMPOSITE SCORE = body_ratio × (1 - vol_ratio/2.0) × or_range_norm')
print('   Combines all three signals into one quality index')
print('   Higher score = stronger body + quieter vol + larger range')
print('='*72)

s['or_range_norm'] = s['or_range'] / s['or_range'].median()
s['composite']     = (s['body_ratio'] *
                      (1 - s['vol_ratio'] / 2.0).clip(lower=0) *
                      s['or_range_norm'])
d20 = s[s['brk_dist'] < 0.20]

pct25 = s['composite'].quantile(0.25)
pct50 = s['composite'].quantile(0.50)
pct75 = s['composite'].quantile(0.75)
print(f'  Composite score percentiles: p25={pct25:.3f}  p50={pct50:.3f}  p75={pct75:.3f}')

bucket_quality(s['composite'],
    [(0,pct25),(pct25,pct50),(pct50,pct75),(pct75,99)],
    [f'Q1 <{pct25:.2f}',f'Q2 {pct25:.2f}–{pct50:.2f}',
     f'Q3 {pct50:.2f}–{pct75:.2f}',f'Q4 >{pct75:.2f}'],
    title='All trades by composite score (quartiles):')

bucket_quality(d20['composite'],
    [(0,pct25),(pct25,pct50),(pct50,pct75),(pct75,99)],
    [f'Q1','Q2','Q3',f'Q4 (top)'],
    df_s=d20, title='Within dist<20% by composite score:')

best_d = v3_sweep(s['composite'], 'composite', [pct25, pct50*0.8, pct50, pct75*0.8, pct75], 'above')

# ════════════════════════════════════════════════════════════════════
# SUMMARY
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('SUMMARY — best threshold per candidate')
print('='*72)
print(f'  {"Candidate":<30} {"Best thresh":>12} {"N3x/yr":>8} {"Perm Beat%":>11} {"Z":>6} {"Valid?"}')
print('  '+'-'*72)
for lbl, best in [('A. body_ratio >X', best_a),
                  ('B. vol_ratio >X (high vol boost)', best_b),
                  ('B2. vol_ratio <X (low vol boost)', best_b2),
                  ('C. or_range >X', best_c),
                  ('D. composite >X', best_d)]:
    if best:
        print(f'  {lbl:<30} {best[2]:>12} {best[3]/3.5:>8.1f} {best[0]:>10.1f}% '
              f'{best[1]:>6.2f} {"✓" if best[0]>=95 else ("~85-94%" if best[0]>=85 else "✗")}')

print(f'\n  Spread reminder: min stop at current floor (OR≥40) = {0.35*40:.0f}pts '
      f'= {SPREAD/(0.35*40)*100:.1f}% spread/stop')
print(f'  For 3× sizing, suggest min OR≥60 → stop≥{0.35*60:.0f}pts '
      f'= {SPREAD/(0.35*60)*100:.1f}% spread/stop (safer)')
