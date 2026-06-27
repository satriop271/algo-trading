"""
Deep-dive validation on two new independent signals:
  1. body < 0.70 → 2× (cap strong OR bars)
  2. vol > 1.3× → 2× (above-median vol = momentum day)

Tests:
  A. Full-period stats vs flat / V2
  B. Walk-forward OOS (5-fold)
  C. Year-by-year consistency
  D. Drawdown & consecutive losses
  E. Concentration check (top N trades)
  F. Monte Carlo (1000 paths)
  G. Interaction with dist<20%: additive, OR, AND
  H. All three combined: body<0.70 + vol>1.3× + dist<20%
  I. Permutation tests (5000 shuffles for accuracy)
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

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

df2 = df.copy(); df2['_hour'] = df2.index.hour
_or_vol = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
_or_vol.index = pd.to_datetime(_or_vol.index)
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

brk_dist = {}; body_ratios = {}; or_ranges = {}; stop_dists = {}

for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)
    body_ratios[day_ts] = abs(ob['close'] - ob['open']) / or_range
    or_ranges[day_ts]   = or_range
    stop_dists[day_ts]  = 0.35 * or_range
    if b1['close'] > ob['high']:
        brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:
        brk_dist[day_ts] = 0.0

s['day_ts']       = s['date'].apply(pd.Timestamp)
s['brk_dist']     = s['day_ts'].map(brk_dist)
s['body_ratio']   = s['day_ts'].map(body_ratios)
s['or_range']     = s['day_ts'].map(or_ranges)
s['vol_ratio']    = s['day_ts'].map(_vol_ratio.to_dict())
s['stop_dist_est']= s['day_ts'].map(stop_dists)
s = s.dropna(subset=['brk_dist','body_ratio','or_range','vol_ratio']).reset_index(drop=True)

NYR = len(s) / 3.5

# ── signal flags ──────────────────────────────────────────────────
F_D20  = s['brk_dist']  < 0.20   # existing V2 signal
F_BODY = s['body_ratio'] < 0.70   # new: cap strong bodies
F_VOL  = s['vol_ratio']  > 1.30   # new: above-median vol

def weighted(df_s, flags_boosts):
    """flags_boosts: list of (flag_series, multiplier). Applied in order — last wins on overlap."""
    w = df_s['r'].copy().astype(float)
    for flag, mult in flags_boosts:
        w[flag] *= mult
    return w

def make_weights(df_s, mode):
    d20  = df_s['brk_dist']  < 0.20
    body = df_s['body_ratio'] < 0.70
    vol  = df_s['vol_ratio']  > 1.30
    r    = df_s['r'].copy().astype(float)
    if mode == 'flat':      return r
    if mode == 'V2':        r[d20]  *= 2.0; return r
    if mode == 'body2x':    r[body] *= 2.0; return r
    if mode == 'vol2x':     r[vol]  *= 2.0; return r
    if mode == 'body_vol_or':   r[body | vol] *= 2.0; return r
    if mode == 'body_vol_and':  r[body & vol] *= 2.0; return r
    if mode == 'V2_body_or':    r[d20 | body] *= 2.0; return r
    if mode == 'V2_vol_or':     r[d20 | vol]  *= 2.0; return r
    if mode == 'V2_body_3x':
        r[d20 & body] *= 3.0; r[d20 & ~body] *= 2.0; return r
    if mode == 'V2_vol_3x':
        r[d20 & vol]  *= 3.0; r[d20 & ~vol]  *= 2.0; return r
    if mode == 'triple':
        # dist<20%: 2×, body<0.70: +1×, vol>1.3×: +1× (stack on top of each other)
        r[d20]  *= 2.0
        r[body & ~d20] *= 2.0
        r[vol  & ~d20 & ~body] *= 2.0
        r[body & d20]  *= 1.5   # body boosts on top of d20
        r[vol  & d20]  *= 1.5
        return r
    if mode == 'V2_body_vol_3x':
        # 3× only if dist<20% AND (body<0.70 OR vol>1.3×), else 2× for dist<20%
        t3 = d20 & (body | vol); t2 = d20 & ~(body | vol)
        r[t3] *= 3.0; r[t2] *= 2.0; return r
    raise ValueError(mode)

def stats(w, label=''):
    n = len(w); nyr = n/3.5
    m = w.mean(); std = w.std()
    sh = round(m/std*np.sqrt(nyr), 2) if std > 0 else 0
    cum = w.cumsum(); mdd = round((cum - cum.cummax()).min(), 2)
    ml=0; cur=0
    for v in w:
        cur = cur+1 if v<0 else 0; ml = max(ml, cur)
    return dict(label=label, n=n, nyr=round(nyr,1), wr=round(100*(w>0).mean(),1),
                exp=round(m,3), sh=sh, tot=round(w.sum(),1), mdd=mdd, mcl=ml)

def hdr():
    print(f'  {"Setup":<42} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>7} '
          f'{"Sharpe":>7} {"Total R":>8} {"MaxDD":>7} {"MCL":>4}')
    print('  '+'-'*96)

def row(m):
    print(f'  {m["label"]:<42} {m["n"]:>4} {m["nyr"]:>5.1f} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}')

def perm(df_s, mode, flag_key, n=5000):
    """Shuffle the specified flag and measure lift."""
    actual = make_weights(df_s, mode).mean()
    if flag_key == 'body':
        vals = df_s['body_ratio'].values.copy()
        np.random.seed(42); ps = []
        for _ in range(n):
            tmp = df_s.copy(); tmp['body_ratio'] = np.random.permutation(vals)
            ps.append(make_weights(tmp, mode).mean())
    elif flag_key == 'vol':
        vals = df_s['vol_ratio'].values.copy()
        np.random.seed(42); ps = []
        for _ in range(n):
            tmp = df_s.copy(); tmp['vol_ratio'] = np.random.permutation(vals)
            ps.append(make_weights(tmp, mode).mean())
    elif flag_key == 'body_vol':
        bv = df_s['body_ratio'].values.copy(); vv = df_s['vol_ratio'].values.copy()
        np.random.seed(42); ps = []
        for _ in range(n):
            tmp = df_s.copy()
            tmp['body_ratio'] = np.random.permutation(bv)
            tmp['vol_ratio']  = np.random.permutation(vv)
            ps.append(make_weights(tmp, mode).mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    return beat, z

def concentration(w, label):
    cum = w.sort_values(ascending=False).cumsum()
    tot = w.sum()
    print(f'  {label}:')
    for pct, n in [(10,None),(20,None),(50,None),(100,None)]:
        nn = max(1, round(len(w)*pct/100))
        top_r = w.nlargest(nn).sum()
        remainder = tot - top_r
        flag = ' ← FRAGILE' if remainder < 0 else ''
        print(f'    top {pct:>3}% ({nn:>3} trades): {top_r:>+7.1f}R  remainder={remainder:>+7.1f}R{flag}')

def wf_oos(df_s, mode, label, folds=5):
    n = len(df_s); fold = n // folds
    results = []
    for i in range(folds):
        te_s = (i+1)*fold; te_e = min(te_s+fold, n) if i < folds-1 else n
        oos = df_s.iloc[te_s:te_e]
        if len(oos) < 5: continue
        w = make_weights(oos, mode)
        nyr = len(oos)/3.5; m = w.mean(); std = w.std()
        sh = round(m/std*np.sqrt(nyr),2) if std > 0 else 0
        t0 = str(oos['date'].iloc[0])[:10]; t1 = str(oos['date'].iloc[-1])[:10]
        results.append((i+1, t0, t1, len(oos), m, sh))
    print(f'\n  Walk-forward OOS [{label}]:')
    print(f'  {"Fold":<6} {"Period":<24} {"N":>4} {"OOS Exp R":>10} {"OOS Sharpe":>11}')
    print('  '+'-'*60)
    for r in results:
        print(f'  Fold {r[0]}  {r[1]}→{r[2]}  {r[3]:>4}  {r[4]:>+10.3f}R  {r[5]:>11.2f}')
    oos_exp = [r[4] for r in results]
    print(f'  OOS avg: {np.mean(oos_exp):>+.3f}R  ({sum(e>0 for e in oos_exp)}/{len(oos_exp)} folds positive)')

def monte_carlo(w, label, n=1000):
    np.random.seed(42)
    finals = []; mdds = []
    for _ in range(n):
        path = np.random.choice(w, size=len(w), replace=True).cumsum()
        finals.append(path[-1])
        mdds.append((path - np.maximum.accumulate(path)).min())
    print(f'  MC {label} (N={n}): '
          f'p5={np.percentile(finals,5):>+.1f}R  p50={np.percentile(finals,50):>+.1f}R  '
          f'p95={np.percentile(finals,95):>+.1f}R  '
          f'p95_MaxDD={np.percentile(mdds,95):>+.1f}R  '
          f'pos_paths={100*(np.array(finals)>0).mean():.0f}%')

# ════════════════════════════════════════════════════════════════════
print('='*72)
print('DEEP DIVE: body<0.70  &  vol>1.3×')
print(f'N={len(s)}  NYR={NYR:.1f}  |  body<0.70: N={F_BODY.sum()}  vol>1.3×: N={F_VOL.sum()}')
print('='*72)

# ════════════════════════════════════════════════════════════════════
# A. FULL-PERIOD OVERVIEW
# ════════════════════════════════════════════════════════════════════
print('\nA. FULL-PERIOD STATS')
hdr()
for mode, lbl in [
    ('flat',            'flat 1%'),
    ('V2',              'V2: dist<20%→2×'),
    ('body2x',          'body<0.70→2× (all trades)'),
    ('vol2x',           'vol>1.3×→2× (all trades)'),
    ('body_vol_or',     'body<0.70 OR vol>1.3×→2×'),
    ('body_vol_and',    'body<0.70 AND vol>1.3×→2×'),
    ('V2_body_or',      'dist<20% OR body<0.70→2×'),
    ('V2_vol_or',       'dist<20% OR vol>1.3×→2×'),
    ('V2_body_3x',      'dist<20%→2×  +body<0.70→3×'),
    ('V2_vol_3x',       'dist<20%→2×  +vol>1.3×→3×'),
    ('V2_body_vol_3x',  'dist<20%→2×  +(body|vol)→3×'),
]:
    w = make_weights(s, mode)
    d20  = s['brk_dist']  < 0.20
    body = s['body_ratio'] < 0.70
    vol  = s['vol_ratio']  > 1.30
    n2 = (d20 | body | vol).sum() if 'or' in mode else '-'
    m = stats(w, lbl)
    row(m)

# ════════════════════════════════════════════════════════════════════
# B. PERMUTATION TESTS (5000 shuffles)
# ════════════════════════════════════════════════════════════════════
print('\nB. PERMUTATION TESTS (5000 shuffles)')
print(f'  {"Mode":<40} {"Beat%":>7} {"Z":>6} {"Valid?"}')
print('  '+'-'*60)
for mode, flag_key, lbl in [
    ('body2x',         'body',     'body<0.70→2×'),
    ('vol2x',          'vol',      'vol>1.3×→2×'),
    ('body_vol_or',    'body_vol', '(body|vol)→2×'),
    ('body_vol_and',   'body_vol', '(body&vol)→2×'),
    ('V2_body_or',     'body',     'V2 OR body<0.70→2×'),
    ('V2_vol_or',      'vol',      'V2 OR vol>1.3×→2×'),
    ('V2_body_3x',     'body',     'V2+body<0.70→3×'),
    ('V2_vol_3x',      'vol',      'V2+vol>1.3×→3×'),
    ('V2_body_vol_3x', 'body_vol', 'V2+(body|vol)→3×'),
]:
    beat, z = perm(s, mode, flag_key, n=5000)
    valid = '✓' if beat>=95 else ('~' if beat>=85 else '✗')
    print(f'  {lbl:<40} {beat:>6.1f}% {z:>6.2f} {valid}')

# ════════════════════════════════════════════════════════════════════
# C. WALK-FORWARD OOS
# ════════════════════════════════════════════════════════════════════
print('\nC. WALK-FORWARD OOS')
for mode, lbl in [('flat','flat'),('V2','V2'),('body2x','body<0.70→2×'),
                   ('vol2x','vol>1.3×→2×'),('V2_body_or','V2 OR body→2×'),
                   ('V2_vol_or','V2 OR vol→2×')]:
    wf_oos(s, mode, lbl)

# ════════════════════════════════════════════════════════════════════
# D. YEAR-BY-YEAR
# ════════════════════════════════════════════════════════════════════
print('\nD. YEAR-BY-YEAR')
modes = ['flat','V2','body2x','vol2x','V2_body_or','V2_vol_or','V2_body_3x','V2_vol_3x']
lbls  = ['flat','V2','body2×','vol2×','V2|body','V2|vol','V2+body3×','V2+vol3×']
print(f'  {"Year":<5} {"N":>4}', end='')
for l in lbls: print(f'{l:>12}', end='')
print(); print('  '+'-'*100)
for yr, g in s.groupby('year'):
    g = g.reset_index(drop=True)
    print(f'  {yr:<5} {len(g):>4}', end='')
    for mode in modes:
        print(f'{make_weights(g, mode).mean():>+12.3f}', end='')
    print()

# ════════════════════════════════════════════════════════════════════
# E. CONCENTRATION CHECK
# ════════════════════════════════════════════════════════════════════
print('\nE. CONCENTRATION CHECK')
for mode, lbl in [('flat','flat'),('V2','V2'),
                   ('body2x','body<0.70→2×'),('vol2x','vol>1.3×→2×'),
                   ('V2_body_or','V2 OR body→2×'),('V2_vol_or','V2 OR vol→2×')]:
    concentration(make_weights(s, mode), lbl)

# ════════════════════════════════════════════════════════════════════
# F. MONTE CARLO
# ════════════════════════════════════════════════════════════════════
print('\nF. MONTE CARLO (1000 paths, bootstrap)')
for mode, lbl in [('flat','flat'),('V2','V2'),
                   ('body2x','body<0.70→2×'),('vol2x','vol>1.3×→2×'),
                   ('V2_body_or','V2|body→2×'),('V2_vol_or','V2|vol→2×')]:
    monte_carlo(make_weights(s, mode), lbl)

# ════════════════════════════════════════════════════════════════════
# G. BODY<0.70 INTUITION — what are the high-body trades doing?
# ════════════════════════════════════════════════════════════════════
print('\nG. BODY RATIO INTUITION — why do high-body trades underperform?')
print(f'  {"Body bucket":<20} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>8} '
      f'{"OR range":>9} {"Stop pts":>9} {"Total R":>8}')
print('  '+'-'*75)
for lo, hi in [(0.20,0.30),(0.30,0.40),(0.40,0.50),(0.50,0.60),(0.60,0.70),(0.70,0.80),(0.80,1.01)]:
    g = s[(s['body_ratio']>=lo)&(s['body_ratio']<hi)]
    if len(g)==0: continue
    print(f'  {lo:.2f}–{hi:.2f}             {len(g):>4} {len(g)/3.5:>5.1f} '
          f'{100*(g["r"]>0).mean():>5.1f}% {g["r"].mean():>+8.3f}R '
          f'{g["or_range"].mean():>8.1f}pts {g["stop_dist_est"].mean():>8.1f}pts '
          f'{g["r"].sum():>+8.1f}R')

# ════════════════════════════════════════════════════════════════════
# H. VOL>1.3× INTUITION
# ════════════════════════════════════════════════════════════════════
print('\nH. VOL RATIO INTUITION')
print(f'  {"Vol bucket":<20} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>8} {"Total R":>8}')
print('  '+'-'*60)
for lo, hi in [(0,0.60),(0.60,0.80),(0.80,1.00),(1.00,1.15),(1.15,1.30),(1.30,1.50),(1.50,2.01)]:
    g = s[(s['vol_ratio']>=lo)&(s['vol_ratio']<hi)]
    if len(g)==0: continue
    print(f'  {lo:.2f}–{hi:.2f}             {len(g):>4} {len(g)/3.5:>5.1f} '
          f'{100*(g["r"]>0).mean():>5.1f}% {g["r"].mean():>+8.3f}R {g["r"].sum():>+8.1f}R')
