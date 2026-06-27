"""
Deep-dive validation of V4: 2% risk when (dist<20%) OR (vol>1.3×) OR (rvol<Q1) OR (atr<0.75)
Tests: concentration, signal decomp, walk-forward full detail, perm vs all baselines,
       max drawdown profile, consecutive loss runs, monthly breakdown, regime stability.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, _    = load_mt5_data('USTEC', 'M30', None)
df500, _ = load_mt5_data('US500', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)
s['month']= s['date'].apply(lambda d: d.month)
df2 = df.copy(); df2['_hour'] = df2.index.hour

# ── build features ───────────────────────────────────────────────────
_or_hi = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['high'].first()
_or_lo = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['low'].first()
_or_op = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['open'].first()
_or_cl = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['close'].first()
_or_vol= df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
for x in [_or_hi,_or_lo,_or_op,_or_cl,_or_vol]: x.index = pd.to_datetime(x.index)
_or_tr     = _or_hi - _or_lo
_atr_20    = _or_tr.rolling(20).mean().shift(1)
_atr_ratio = _or_tr / _atr_20
_or_ret    = (_or_cl - _or_op) / _or_op
_rvol      = _or_ret.rolling(20).std().shift(1) * np.sqrt(252) * 100
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

df500_2 = df500.copy(); df500_2['_hour'] = df500_2.index.hour
_s500_op = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['open'].first()
_s500_cl = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['close'].first()
for x in [_s500_op,_s500_cl]: x.index = pd.to_datetime(x.index)

brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]; or_range = ob['high']-ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)
    if   b1['close'] > ob['high']: brk_dist[day_ts] = (b1['close']-ob['high'])/or_range
    elif b1['close'] < ob['low']:  brk_dist[day_ts] = (ob['low']-b1['close'])/or_range
    else:                          brk_dist[day_ts] = 0.0

s['day_ts']   = s['date'].apply(pd.Timestamp)
s['brk_dist'] = s['day_ts'].map(brk_dist)
s['vol_ratio']= s['day_ts'].map(_vol_ratio.to_dict())
s['atr_ratio']= s['day_ts'].map(_atr_ratio.to_dict())
s['rvol']     = s['day_ts'].map(_rvol.to_dict())
s = s.dropna(subset=['brk_dist','vol_ratio','atr_ratio','rvol']).reset_index(drop=True)

RVOL_Q1   = s['rvol'].quantile(0.25)
F_D20     = s['brk_dist'] < 0.20
F_VOL     = s['vol_ratio'] > 1.30
F_RVOL    = s['rvol'] < RVOL_Q1
F_ATR     = s['atr_ratio'] < 0.75
F_V3      = F_D20 | F_VOL
F_V4      = F_D20 | F_VOL | F_RVOL | F_ATR

NYR = len(s) / 3.5
print(f'N={len(s)}  NYR={NYR:.1f}  RVOL_Q1={RVOL_Q1:.2f}%\n')

def wt(flag, mult=2.0):
    w = s['r'].copy().astype(float); w[flag] *= mult; return w

def sh(w): return round(w.mean()/w.std()*(len(w)/3.5)**0.5,2) if w.std()>0 else 0
def mk(b): return '✓' if b>=95 else ('~' if b>=85 else '✗')

W_FLAT = s['r']
W_V3   = wt(F_V3)
W_V4   = wt(F_V4)

def section(t): print(f'\n{"="*72}\n{t}\n{"="*72}')

# ════════════════════════════════════════════════════════════════════
section('1. HEADLINE STATS — V1 flat vs V3 vs V4')
print(f'  {"Config":<20} {"N2x/yr":>6} {"Exp R":>8} {"WR":>6} {"Sharpe":>7} {"MaxDD":>7} {"Total R":>8}')
print('  '+'-'*65)
for lbl, w, flag in [('V1 flat', W_FLAT, pd.Series([False]*len(s))),
                     ('V3',      W_V3,   F_V3),
                     ('V4',      W_V4,   F_V4)]:
    n2x = flag.sum()
    cum  = w.cumsum()
    maxdd= (cum - cum.cummax()).min()
    print(f'  {lbl:<20} {n2x/3.5:>6.1f} {w.mean():>+8.3f}R {100*(w>0).mean():>5.1f}% '
          f'{sh(w):>7.2f} {maxdd:>+7.2f}R {w.sum():>+8.1f}R')

# ════════════════════════════════════════════════════════════════════
section('2. SIGNAL DECOMPOSITION — 16 buckets (all 4-signal combinations)')
combos = list(__import__('itertools').product([0,1], repeat=4))
print(f'  {"D20":>3} {"VOL":>3} {"RVOL":>4} {"ATR":>3}  {"N":>4} {"N/yr":>5} {"WR":>6} {"Exp R":>8} {"Total R":>8}')
print('  '+'-'*56)
rows = []
for bits in combos:
    d20, vol, rv, atr = bits
    mask = ((F_D20==bool(d20)) & (F_VOL==bool(vol)) &
            (F_RVOL==bool(rv)) & (F_ATR==bool(atr)))
    g = s[mask]
    if len(g) == 0: continue
    rows.append((g['r'].mean(), bits, len(g), g))

rows.sort(key=lambda x: x[0], reverse=True)
for exp_r, bits, n, g in rows:
    d20, vol, rv, atr = bits
    in_v4 = bool(d20 or vol or rv or atr)
    tag = '← 2×' if in_v4 else '   1×'
    print(f'  {"Y" if d20 else ".":>3} {"Y" if vol else ".":>3} {"Y" if rv else ".":>4} {"Y" if atr else ".":>3}  '
          f'{n:>4} {n/3.5:>5.1f} {100*(g["r"]>0).mean():>5.1f}% '
          f'{g["r"].mean():>+8.3f}R {g["r"].sum():>+8.1f}R  {tag}')

# ════════════════════════════════════════════════════════════════════
section('3. YEAR-BY-YEAR DETAIL')
print(f'  {"Year":<6} {"N":>3} {"N2x":>4} {"Boost%":>7} {"WR":>6} {"Exp R":>8} '
      f'{"Flat R":>8} {"Delta":>7} {"Sh":>5} {"MaxDD":>7}')
print('  '+'-'*72)
for yr in sorted(s['year'].unique()):
    g  = s[s['year']==yr].reset_index(drop=True)
    f4 = F_V4[s['year']==yr].reset_index(drop=True)
    wyr = g['r'].copy().astype(float); wyr[f4] *= 2.0
    wflat = g['r']
    cum  = wyr.cumsum(); maxdd = (cum - cum.cummax()).min()
    n2x  = f4.sum()
    print(f'  {yr:<6} {len(g):>3} {n2x:>4} {100*n2x/len(g):>6.1f}% '
          f'{100*(wyr>0).mean():>5.1f}% {wyr.mean():>+8.3f}R '
          f'{wflat.mean():>+8.3f}R {wyr.mean()-wflat.mean():>+7.3f}R '
          f'{sh(wyr):>5.2f} {maxdd:>+7.2f}R')
print()
# V3 comparison same format
print('  V3 year-by-year for comparison:')
for yr in sorted(s['year'].unique()):
    g  = s[s['year']==yr].reset_index(drop=True)
    f3 = F_V3[s['year']==yr].reset_index(drop=True)
    wyr = g['r'].copy().astype(float); wyr[f3] *= 2.0
    cum = wyr.cumsum(); maxdd = (cum - cum.cummax()).min()
    print(f'  {yr:<6} {len(g):>3} {f3.sum():>4} {wyr.mean():>+.3f}R  MaxDD={maxdd:>+.2f}R')

# ════════════════════════════════════════════════════════════════════
section('4. MONTHLY BREAKDOWN (avg R per month, V4 vs flat)')
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
print(f'  {"Month":<6} {"N":>3} {"N2x":>4} {"WR":>6} {"V4 Exp R":>9} {"Flat Exp R":>10}')
print('  '+'-'*48)
for m in range(1, 13):
    g   = s[s['month']==m].reset_index(drop=True)
    if len(g) == 0: continue
    f4m = F_V4[s['month']==m].reset_index(drop=True)
    wm  = g['r'].copy().astype(float); wm[f4m] *= 2.0
    print(f'  {month_names[m-1]:<6} {len(g):>3} {f4m.sum():>4} '
          f'{100*(wm>0).mean():>5.1f}% {wm.mean():>+9.3f}R {g["r"].mean():>+10.3f}R')

# ════════════════════════════════════════════════════════════════════
section('5. CONCENTRATION CHECK (top trades as % of total profit)')
w_v4_arr = W_V4.values.copy()
total_r   = w_v4_arr.sum()
top_r     = np.sort(w_v4_arr)[::-1]
print(f'  Total R = {total_r:+.1f}R over {len(w_v4_arr)} trades')
print()
print(f'  {"Top N":<10} {"Cumul R":>8} {"% of total":>11} {"Flip neg?":>10}')
print('  '+'-'*44)
cum = 0
flip_tier = None
for n_top in [10, 20, 50, 100, 150, 198]:
    if n_top > len(top_r): n_top = len(top_r)
    cum_top = top_r[:n_top].sum()
    rem = total_r - cum_top
    pct = 100 * cum_top / total_r if total_r != 0 else 0
    flips = rem < 0
    tag = '<< FRAGILE' if flips and flip_tier is None else ''
    if flips and flip_tier is None: flip_tier = n_top
    print(f'  Top {n_top:<6} {cum_top:>+8.1f}R {pct:>10.1f}%  {"YES" if flips else "no":>9}  {tag}')
if flip_tier is None:
    print('\n  Concentration check PASSED — no tier flips profit negative')
else:
    print(f'\n  WARNING — Fragile: profitability depends on top {flip_tier} trades')

# ════════════════════════════════════════════════════════════════════
section('6. DRAWDOWN AND LOSS RUNS — V4 vs V3 vs flat')
for lbl, w in [('V4', W_V4), ('V3', W_V3), ('Flat', W_FLAT)]:
    arr  = w.values
    cum  = arr.cumsum()
    maxdd= (cum - np.maximum.accumulate(cum)).min()
    # max consecutive losses (on weighted series, count negative trades)
    neg  = (arr < 0).astype(int)
    mcl  = max((sum(1 for _ in g) for k,g in __import__('itertools').groupby(neg) if k==1), default=0)
    # avg loss
    losses = arr[arr < 0]
    avg_loss = losses.mean() if len(losses) > 0 else 0
    # calmar-like: annualized return / maxdd
    ann_r = arr.mean() * NYR
    calmar = ann_r / abs(maxdd) if maxdd != 0 else 0
    print(f'  {lbl:<6}: MaxDD={maxdd:>+.2f}R  MCL={mcl}  AvgLoss={avg_loss:>+.3f}R  '
          f'AnnR={ann_r:>+.2f}R  Calmar={calmar:.2f}')

# ════════════════════════════════════════════════════════════════════
section('7. PERMUTATION — 5000 shuffles, multiple baselines')
def perm_2x(flag, n=5000, seed=42):
    actual = wt(flag).mean(); fv = flag.values.copy()
    rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        w = s['r'].copy().astype(float); w[sh2] *= 2.0; ps.append(w.mean())
    ps = np.array(ps); b = 100*(ps<actual).mean(); z = (actual-ps.mean())/ps.std()
    return b, z

def perm_v3_ext(flag_new, n=5000, seed=43):
    base = F_V3
    def fn(f): w = s['r'].copy().astype(float); w[base|f] *= 2.0; return w.mean()
    actual = fn(flag_new); fv = flag_new.values.copy()
    rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        ps.append(fn(pd.Series(sh2, index=s.index).astype(bool)))
    ps = np.array(ps); b = 100*(ps<actual).mean(); z = (actual-ps.mean())/ps.std()
    return b, z

# V4 as standalone (all 4 signals shuffled together)
b_v4, z_v4 = perm_2x(F_V4)
print(f'  V4 standalone perm:        {b_v4:>6.1f}%  Z={z_v4:.2f}  {mk(b_v4)}')

# V4 as V3 extension (only the new signals shuffled: RVOL + ATR)
F_NEW = F_RVOL | F_ATR
b_ext, z_ext = perm_v3_ext(F_NEW)
print(f'  V3 → V4 extension perm:    {b_ext:>6.1f}%  Z={z_ext:.2f}  {mk(b_ext)}')

# individual new signals vs V3
b_rv, z_rv = perm_v3_ext(F_RVOL)
b_at, z_at = perm_v3_ext(F_ATR)
print(f'  V3+RVOL perm:              {b_rv:>6.1f}%  Z={z_rv:.2f}  {mk(b_rv)}')
print(f'  V3+ATR perm:               {b_at:>6.1f}%  Z={z_at:.2f}  {mk(b_at)}')

# ════════════════════════════════════════════════════════════════════
section('8. WALK-FORWARD OOS — 5 folds, V4 vs V3 vs flat side-by-side')
years  = sorted(s['year'].unique()); ny = len(years)
n_folds = min(5, ny-1)
print(f'  {"Fold":<6} {"OOS yr":>6} {"N":>4}  '
      f'{"V4 Exp":>8} {"V3 Exp":>8} {"Flat":>7}  {"V4>V3":>6} {"V4>Flat":>7}')
print('  '+'-'*64)
n_v4_beats_v3 = 0; n_v4_beats_flat = 0
for fold in range(n_folds):
    cutoff  = ny - n_folds + fold
    if cutoff < 1: continue
    oos_yr  = years[cutoff]
    oos     = s[s['year']==oos_yr].reset_index(drop=True)
    if len(oos) == 0: continue
    f4  = F_V4[s['year']==oos_yr].reset_index(drop=True)
    f3  = F_V3[s['year']==oos_yr].reset_index(drop=True)
    wv4 = oos['r'].copy().astype(float); wv4[f4] *= 2.0
    wv3 = oos['r'].copy().astype(float); wv3[f3] *= 2.0
    v4b = '✓' if wv4.mean() > wv3.mean() else '✗'
    fb  = '✓' if wv4.mean() > oos['r'].mean() else '✗'
    if wv4.mean() > wv3.mean(): n_v4_beats_v3 += 1
    if wv4.mean() > oos['r'].mean(): n_v4_beats_flat += 1
    print(f'  {fold+1:<6} {oos_yr:>6} {len(oos):>4}  '
          f'{wv4.mean():>+8.3f}R {wv3.mean():>+8.3f}R {oos["r"].mean():>+7.3f}R  '
          f'{v4b:>6} {fb:>7}')
print(f'\n  V4>V3: {n_v4_beats_v3}/{n_folds}  V4>Flat: {n_v4_beats_flat}/{n_folds}')

# ════════════════════════════════════════════════════════════════════
section('9. MONTE CARLO — 2000 bootstrap paths, all three configs')
def mc(w_arr, n=2000, seed=99):
    rng = np.random.default_rng(seed); arr = w_arr.values; n_t = len(arr)
    finals = [arr[rng.integers(0,n_t,n_t)].mean() for _ in range(n)]
    finals = np.array(finals)
    return (finals>0).mean()*100, finals.mean(), finals.std(), np.percentile(finals,5)

for lbl, w in [('V4', W_V4), ('V3', W_V3), ('Flat', W_FLAT)]:
    pos, mn, sd, p5 = mc(w)
    print(f'  {lbl:<6}: {pos:>5.1f}% paths positive  '
          f'MC mean={mn:>+.3f}R  std={sd:.3f}  5th pct={p5:>+.3f}R  {mk(pos)}')

# ════════════════════════════════════════════════════════════════════
section('10. SIGNAL STABILITY — does each new signal hold in isolation?')
new_signals = [
    ('rvol<Q1 alone (V1+rvol)', F_RVOL),
    ('atr<0.75 alone (V1+atr)', F_ATR),
    ('rvol<Q1 + atr<0.75',      F_RVOL | F_ATR),
]
for lbl, flag in new_signals:
    w_s = wt(flag)
    b, z = perm_2x(flag)
    cum = w_s.cumsum(); maxdd = (cum - cum.cummax()).min()
    print(f'  {lbl:<36}: N2x={flag.sum():>3} ({flag.sum()/3.5:.1f}/yr)  '
          f'Exp={w_s.mean():>+.3f}R  Sh={sh(w_s):.2f}  '
          f'Perm={b:.1f}%{mk(b)}  MaxDD={maxdd:>+.2f}R')
