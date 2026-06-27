"""
Sweep rvol window (5, 10, 15, 20, 30, 40, 60 days) and threshold (Q1, Q2, fixed).
Goal: is 20d the optimal window, or arbitrary?
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, _ = load_mt5_data('USTEC', 'M30', None)
with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)
df2 = df.copy(); df2['_hour'] = df2.index.hour

_or_op = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['open'].first()
_or_cl = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['close'].first()
_or_hi = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['high'].first()
_or_lo = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['low'].first()
_or_vol= df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
for x in [_or_op, _or_cl, _or_hi, _or_lo, _or_vol]: x.index = pd.to_datetime(x.index)

_or_ret    = (_or_cl - _or_op) / _or_op
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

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
s = s.dropna(subset=['brk_dist','vol_ratio']).reset_index(drop=True)

F_V3_base = (s['brk_dist'] < 0.20) | (s['vol_ratio'] > 1.30)

def sh(w): return round(w.mean()/w.std()*(len(s)/3.5)**0.5,2) if w.std()>0 else 0

def perm_v3_ext(flag_new, n=3000, seed=42):
    def fn(f):
        w = s['r'].copy().astype(float); w[F_V3_base|f] *= 2.0; return w.mean()
    actual = fn(flag_new); fv = flag_new.values.copy()
    rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        ps.append(fn(pd.Series(sh2, index=s.index).astype(bool)))
    ps = np.array(ps); b = 100*(ps<actual).mean(); z = (actual-ps.mean())/ps.std()
    return b, z

def perm_standalone(flag, n=3000, seed=42):
    actual = s['r'].copy().astype(float); actual[flag] *= 2.0; actual = actual.mean()
    fv = flag.values.copy(); rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        w = s['r'].copy().astype(float); w[sh2] *= 2.0; ps.append(w.mean())
    ps = np.array(ps); b = 100*(ps<actual).mean(); z = (actual-ps.mean())/ps.std()
    return b, z

def mk(b): return '✓' if b>=95 else ('~' if b>=85 else '✗')

WINDOWS = [5, 10, 15, 20, 25, 30, 40, 60]

print('='*80)
print('RVOL WINDOW SWEEP — Q1 threshold (bottom 25%)')
print('='*80)
print(f'  {"Win":>4} {"N":>4} {"N2x":>4} {"Q1%":>6} {"Exp R":>8} {"Sh":>5}  '
      f'{"StandPerm":>10} {"Z":>5}  {"V3+Perm":>9} {"Z":>5}')
print('  '+'-'*72)

rows = []
for w in WINDOWS:
    rvol_ser = _or_ret.rolling(w).std().shift(1) * np.sqrt(252) * 100
    s['rvol_w'] = s['day_ts'].map(rvol_ser.to_dict())
    sv = s.dropna(subset=['rvol_w'])
    if len(sv) < 100: continue
    q1 = sv['rvol_w'].quantile(0.25)
    flag = sv['rvol_w'] < q1
    n2x  = flag.sum()
    wt   = sv['r'].copy().astype(float); wt[flag] *= 2.0
    exp_r = wt.mean()
    sharpe = sh(wt)
    # perm on full s
    flag_full = pd.Series(False, index=s.index)
    flag_full[sv.index] = flag.values
    bs, zs = perm_standalone(flag_full)
    bv, zv = perm_v3_ext(flag_full)
    rows.append((w, len(sv), n2x, q1, exp_r, sharpe, bs, zs, bv, zv))
    print(f'  {w:>4} {len(sv):>4} {n2x:>4} {q1:>5.2f}% {exp_r:>+8.3f}R {sharpe:>5.2f}  '
          f'{bs:>9.1f}%{mk(bs)} {zs:>5.2f}  {bv:>8.1f}%{mk(bv)} {zv:>5.2f}')

# Fixed threshold sweep at optimal windows
print()
print('='*80)
print('RVOL WINDOW × THRESHOLD HEATMAP — standalone perm % (3000 shuffles)')
print('='*80)
THRESHOLDS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]  # fixed % ann thresholds
print(f'  {"Win":>4}', end='')
for t in THRESHOLDS: print(f'  {t:.1f}%', end='')
print()
print('  '+'-'*(6+len(THRESHOLDS)*7))

for w in WINDOWS:
    rvol_ser = _or_ret.rolling(w).std().shift(1) * np.sqrt(252) * 100
    s['rvol_w'] = s['day_ts'].map(rvol_ser.to_dict())
    print(f'  {w:>4}', end='')
    for t in THRESHOLDS:
        flag_full = pd.Series(False, index=s.index)
        sv = s.dropna(subset=['rvol_w'])
        flag = sv['rvol_w'] < t
        if flag.sum() < 5:
            print(f'  {"—":>5}', end=''); continue
        flag_full[sv.index] = flag.values
        b, z = perm_standalone(flag_full, n=2000)
        sym = '✓' if b>=95 else ('~' if b>=85 else ' ')
        print(f'  {b:>4.0f}{sym}', end='')
    print()

# Decay analysis: how quickly does rvol signal decay vs flat at different windows?
print()
print('='*80)
print('SIGNAL QUALITY vs WINDOW — bucket Exp R for best threshold per window')
print('='*80)
print(f'  Examining how trade quality varies with the look-back period')
print(f'  {"Win":>4}  {"Low rvol (boosted)":>30}  {"High rvol (not boosted)":>28}  {"Spread"}')
print(f'  {"":>4}  {"N":>4} {"WR":>6} {"Exp R":>8}  {"N":>4} {"WR":>6} {"Exp R":>8}  {"Delta":>8}')
print('  '+'-'*74)
for w in WINDOWS:
    rvol_ser = _or_ret.rolling(w).std().shift(1) * np.sqrt(252) * 100
    s['rvol_w'] = s['day_ts'].map(rvol_ser.to_dict())
    sv = s.dropna(subset=['rvol_w']).reset_index(drop=True)
    q1 = sv['rvol_w'].quantile(0.25)
    lo = sv[sv['rvol_w'] < q1]; hi = sv[sv['rvol_w'] >= q1]
    delta = lo['r'].mean() - hi['r'].mean()
    print(f'  {w:>4}  {len(lo):>4} {100*(lo["r"]>0).mean():>5.1f}% {lo["r"].mean():>+8.3f}R  '
          f'{len(hi):>4} {100*(hi["r"]>0).mean():>5.1f}% {hi["r"].mean():>+8.3f}R  {delta:>+8.3f}R')

print()
print('='*80)
print('AUTOCORRELATION CHECK — how persistent is rvol? (informs optimal window)')
print('='*80)
for lag in [1, 5, 10, 20]:
    r = _or_ret.autocorr(lag=lag)
    print(f'  OR bar return autocorr lag={lag:>2}: {r:>+.3f}')
# rvol 20d autocorr
rvol20 = _or_ret.rolling(20).std().shift(1)
for lag in [1, 5, 10, 20]:
    r = rvol20.dropna().autocorr(lag=lag)
    print(f'  rvol(20d) autocorr lag={lag:>2}:     {r:>+.3f}')
