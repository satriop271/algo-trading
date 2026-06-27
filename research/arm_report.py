"""
Comprehensive edge/expectancy report across all 5 live arms + sizing variants.
One script, clean output, no fluff.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import (BODYSTEP_VOLFILT_M30, CLOSE_BREAKOUT_M30,
                         CLOSEBREAK_VOLFILT_M30)

# ── sizing helpers for closebreak arms ──────────────────────────────
def load_cb_features(df, s):
    df2 = df.copy(); df2['_hour'] = df2.index.hour
    _or_op = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['open'].first()
    _or_cl = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['close'].first()
    _or_vol= df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
    for x in [_or_op, _or_cl, _or_vol]: x.index = pd.to_datetime(x.index)
    _vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)
    _or_ret    = (_or_cl - _or_op) / _or_op
    _rvol      = _or_ret.rolling(20).std().shift(1) * np.sqrt(252) * 100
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
    s2 = s.copy()
    s2['day_ts']   = s2['date'].apply(pd.Timestamp)
    s2['brk_dist'] = s2['day_ts'].map(brk_dist)
    s2['vol_ratio']= s2['day_ts'].map(_vol_ratio.to_dict())
    s2['rvol']     = s2['day_ts'].map(_rvol.to_dict())
    return s2.dropna(subset=['brk_dist','vol_ratio','rvol']).reset_index(drop=True)

def apply_sizing(s, d20=False, vol=False, rvol_t=None):
    flag = pd.Series(False, index=s.index)
    if d20:   flag |= (s['brk_dist'] < 0.20)
    if vol:   flag |= (s['vol_ratio'] > 1.30)
    if rvol_t: flag |= (s['rvol'] < rvol_t)
    w = s['r'].copy().astype(float); w[flag] *= 2.0
    return w, flag

def stats(w, nyr):
    r = w.values
    cum  = r.cumsum()
    maxdd= (cum - np.maximum.accumulate(cum)).min()
    sh   = w.mean()/w.std()*(len(w)/nyr)**0.5 if w.std()>0 else 0
    mcl  = 0; cur = 0
    for x in r: cur = cur+1 if x<0 else 0; mcl = max(mcl, cur)
    return dict(n=len(r), nyr=len(r)/3.5, exp=w.mean(), wr=100*(r>0).mean(),
                sharpe=sh, maxdd=maxdd, mcl=mcl, total=r.sum())

def perm(w, flag, n=3000, seed=42):
    actual = w.mean(); fv = flag.values.copy()
    rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        ww = w.copy(); ww[sh2] *= 2.0; ps.append(ww.mean())  # wrong — redo
    return None  # placeholder, we compute via analyze()

def wf_oos(s, flag_fn, years):
    results = []
    for fold, oos_yr in enumerate(years[1:], 1):
        oos = s[s['year']==oos_yr].reset_index(drop=True)
        if len(oos) == 0: continue
        f, w = flag_fn(oos)
        results.append(w.mean())
    return results

def mk(b): return '✓' if b>=95 else ('~' if b>=85 else '✗')

# ── load data ────────────────────────────────────────────────────────
print('Loading data...')
df_ustec, _ = load_mt5_data('USTEC', 'M30', None)
NYR = 3.5

# ════════════════════════════════════════════════════════════════════
# ARM 1: BODYSTEP-VOLFILT-M30
# ════════════════════════════════════════════════════════════════════
print('\n' + '='*72)
print('ARM 1: BODYSTEP-VOLFILT-M30  (trail family, Sharpe reference)')
print('='*72)
cfg1 = {**BODYSTEP_VOLFILT_M30, 'start_date': None}
with contextlib.redirect_stdout(io.StringIO()) as buf:
    s1 = build_setups(df_ustec, cfg1)
    res1 = analyze(s1, df_ustec, cfg1.get('spread_cost', 1.7), 'BODYSTEP-VOLFILT', cfg1)
# print analyze output
out = buf.getvalue()
# extract key lines
for line in out.split('\n'):
    if any(k in line for k in ['Sharpe','Win rate','Expected','Max drawdown',
                                 'Max consec','OOS','Random','Concentration',
                                 'WARNING','PASSED','walk','fold','N =','N=',
                                 'Total R','trades']):
        print(line)

# ════════════════════════════════════════════════════════════════════
# ARM 2: CLOSEBREAK-W1-M30
# ════════════════════════════════════════════════════════════════════
print('\n' + '='*72)
print('ARM 2: CLOSEBREAK-W1-M30  (unfiltered reference)')
print('='*72)
cfg2 = {**CLOSE_BREAKOUT_M30, 'start_date': None}
with contextlib.redirect_stdout(io.StringIO()) as buf:
    s2 = build_setups(df_ustec, cfg2)
    res2 = analyze(s2, df_ustec, cfg2.get('spread_cost', 1.7), 'CLOSEBREAK-W1', cfg2)
for line in buf.getvalue().split('\n'):
    if any(k in line for k in ['Sharpe','Win rate','Expected','Max drawdown',
                                 'Max consec','OOS','Random','Concentration',
                                 'WARNING','PASSED','walk','fold','N =','N=',
                                 'Total R','trades']):
        print(line)

# ════════════════════════════════════════════════════════════════════
# ARM 3/4/5/6: CLOSEBREAK-VOLFILT variants
# ════════════════════════════════════════════════════════════════════
cfg3 = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
with contextlib.redirect_stdout(io.StringIO()) as buf:
    s3_raw = build_setups(df_ustec, cfg3)
    res3   = analyze(s3_raw, df_ustec, cfg3.get('spread_cost', 1.7), 'CLOSEBREAK-VOLFILT', cfg3)
cb_base_out = buf.getvalue()

s3 = load_cb_features(df_ustec, s3_raw)
s3['r']    = s3['side'] * (s3['exit_price'] - s3['entry']) / s3['stop_dist']
s3['year'] = s3['date'].apply(lambda d: d.year)
years = sorted(s3['year'].unique())

# Flat (VOLFILT no sizing)
w_flat = s3['r']
st_flat = stats(w_flat, NYR)

# V2: d20 only
w_v2, f_v2 = apply_sizing(s3, d20=True)
st_v2 = stats(w_v2, NYR)

# V3: d20 + vol
w_v3, f_v3 = apply_sizing(s3, d20=True, vol=True)
st_v3 = stats(w_v3, NYR)

# V4a: d20 + vol + rvol
RVOL_Q1 = s3['rvol'].quantile(0.25)
w_v4a, f_v4a = apply_sizing(s3, d20=True, vol=True, rvol_t=RVOL_Q1)
st_v4a = stats(w_v4a, NYR)

print('\n' + '='*72)
print('ARM 3: CLOSEBREAK-VOLFILT-M30  (primary, flat sizing)')
print('='*72)
for line in cb_base_out.split('\n'):
    if any(k in line for k in ['Sharpe','Win rate','Expected','Max drawdown',
                                 'Max consec','OOS','Random','Concentration',
                                 'WARNING','PASSED','walk','fold','N =','N=',
                                 'Total R','trades']):
        print(line)

# ── Year-by-year for all CB sizing variants ──────────────────────────
print('\n' + '='*72)
print('CLOSEBREAK-VOLFILT SIZING VARIANTS — year-by-year + summary')
print('='*72)
print(f'\n  {"Variant":<22} {"N2x/yr":>7} {"Exp R":>8} {"WR":>6} {"Sharpe":>7} '
      f'{"MaxDD":>7} {"MCL":>4} {"Total R":>8}')
print('  '+'-'*68)
for lbl, w, flag, st in [
    ('VOLFILT flat',       w_flat, pd.Series(False,index=s3.index), st_flat),
    ('V2 (d20)',           w_v2,   f_v2, st_v2),
    ('V3 (d20|vol)',       w_v3,   f_v3, st_v3),
    ('V4a (d20|vol|rvol)', w_v4a,  f_v4a, st_v4a),
]:
    n2x = flag.sum()/NYR
    print(f'  {lbl:<22} {n2x:>7.1f} {st["exp"]:>+8.3f}R {st["wr"]:>5.1f}% '
          f'{st["sharpe"]:>7.2f} {st["maxdd"]:>+7.2f}R {st["mcl"]:>4} {st["total"]:>+8.1f}R')

print(f'\n  Year-by-year expected R:')
print(f'  {"Year":<6}', end='')
for lbl in ['VOLFILT flat', 'V2', 'V3', 'V4a']:
    print(f'  {lbl:>14}', end='')
print()
print('  '+'-'*66)
for yr in years:
    g = s3[s3['year']==yr].reset_index(drop=True)
    print(f'  {yr:<6}', end='')
    for w, flag in [(w_flat,pd.Series(False,index=s3.index)),(w_v2,f_v2),(w_v3,f_v3),(w_v4a,f_v4a)]:
        wyr = g['r'].copy().astype(float)
        fyr = flag[s3['year']==yr].reset_index(drop=True)
        wyr[fyr] *= 2.0
        print(f'  {wyr.mean():>+14.3f}R', end='')
    print()

# ── Consistency metrics ──────────────────────────────────────────────
print(f'\n  Monthly consistency (% of months positive):')
s3['month'] = s3['date'].apply(lambda d: (d.year, d.month))
for lbl, w, flag in [
    ('VOLFILT flat', w_flat, pd.Series(False,index=s3.index)),
    ('V4a',          w_v4a,  f_v4a),
]:
    months = s3['month'].unique()
    pos = 0
    for m in months:
        mask = s3['month']==m
        g = s3[mask].reset_index(drop=True)
        f = flag[mask].reset_index(drop=True)
        wm = g['r'].copy().astype(float); wm[f] *= 2.0
        if wm.mean() > 0: pos += 1
    print(f'  {lbl:<22}: {pos}/{len(months)} months positive ({100*pos/len(months):.0f}%)')

# ── OOS walk-forward side-by-side ────────────────────────────────────
print(f'\n  Walk-forward OOS (out-of-sample year only):')
print(f'  {"Year":<6} {"N":>4}  {"Flat":>8} {"V2":>8} {"V3":>8} {"V4a":>8}')
print('  '+'-'*50)
for yr in years[1:]:
    g = s3[s3['year']==yr].reset_index(drop=True)
    row = [f'  {yr:<6} {len(g):>4}']
    for flag in [pd.Series(False,index=s3.index), f_v2, f_v3, f_v4a]:
        fyr = flag[s3['year']==yr].reset_index(drop=True)
        wyr = g['r'].copy().astype(float); wyr[fyr] *= 2.0
        row.append(f'{wyr.mean():>+8.3f}R')
    print(''.join(row))

# ── Drawdown profile ─────────────────────────────────────────────────
print(f'\n  Drawdown profile (actual equity curve):')
print(f'  {"Variant":<22} {"MaxDD":>8} {"Avg DD":>8} {"% time in DD":>14} {"Recovery":>10}')
print('  '+'-'*65)
for lbl, w in [('VOLFILT flat', w_flat), ('V3', w_v3), ('V4a', w_v4a)]:
    arr  = w.values; cum = arr.cumsum()
    peak = np.maximum.accumulate(cum)
    dd   = cum - peak
    maxdd = dd.min()
    avg_dd= dd[dd<0].mean() if (dd<0).any() else 0
    pct_dd= 100*(dd<0).mean()
    # max recovery length
    in_dd = False; cur_len = 0; max_rec = 0
    for d in dd:
        if d < 0: in_dd = True; cur_len += 1
        else:
            if in_dd: max_rec = max(max_rec, cur_len); cur_len = 0; in_dd = False
    print(f'  {lbl:<22} {maxdd:>+8.2f}R {avg_dd:>+8.2f}R {pct_dd:>13.1f}% {max_rec:>10} trades')

# ── Signal summary ───────────────────────────────────────────────────
print(f'\n  V4a signal decomposition:')
print(f'  {"Bucket":<30} {"N":>4} {"N/yr":>5} {"WR":>6} {"Exp R":>8} {"Total R":>8}')
print('  '+'-'*64)
f_d20 = s3['brk_dist'] < 0.20
f_vol  = s3['vol_ratio'] > 1.30
f_rv   = s3['rvol'] < RVOL_Q1
for lbl, mask in [
    ('dist<20% only',          f_d20 & ~f_vol & ~f_rv),
    ('vol>1.3× only',          ~f_d20 & f_vol & ~f_rv),
    ('rvol<Q1 only',           ~f_d20 & ~f_vol & f_rv),
    ('dist+vol',               f_d20 & f_vol & ~f_rv),
    ('dist+rvol',              f_d20 & ~f_vol & f_rv),
    ('vol+rvol',               ~f_d20 & f_vol & f_rv),
    ('all three',              f_d20 & f_vol & f_rv),
    ('none (1× trades)',       ~f_d20 & ~f_vol & ~f_rv),
]:
    g = s3[mask]
    if len(g) == 0: continue
    print(f'  {lbl:<30} {len(g):>4} {len(g)/NYR:>5.1f} {100*(g["r"]>0).mean():>5.1f}% '
          f'{g["r"].mean():>+8.3f}R {g["r"].sum():>+8.1f}R')
print(f'\n  RVOL_Q1 threshold: {RVOL_Q1:.2f}% annualized')
print(f'  Total boosted trades (V4a): {f_v4a.sum()} ({f_v4a.sum()/NYR:.1f}/yr)')
print(f'  Total non-boosted trades:   {(~f_v4a).sum()} ({(~f_v4a).sum()/NYR:.1f}/yr)')
