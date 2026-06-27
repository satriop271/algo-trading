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

body_ratios = {}; brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)
    body_ratios[day_ts] = abs(ob['close'] - ob['open']) / or_range
    if b1['close'] > ob['high']:   brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:  brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:                          brk_dist[day_ts] = 0.0

s['day_ts']     = s['date'].apply(pd.Timestamp)
s['body_ratio'] = s['day_ts'].map(body_ratios)
s['brk_dist']   = s['day_ts'].map(brk_dist)
s['vol_ratio']  = s['day_ts'].map(_vol_ratio.to_dict())
s = s.dropna(subset=['body_ratio','brk_dist','vol_ratio']).reset_index(drop=True)

f_body = s['body_ratio'] < 0.70
f_high = s['body_ratio'] >= 0.70

print(f'Current (all): {len(s)} trades  {len(s)/3.5:.1f}/yr')
print(f'body<0.70 keep: {f_body.sum()}  {f_body.sum()/3.5:.1f}/yr  WR={100*(s[f_body]["r"]>0).mean():.1f}%  Exp={s[f_body]["r"].mean():+.3f}R')
print(f'body>=0.70 drop: {f_high.sum()}  {f_high.sum()/3.5:.1f}/yr  WR={100*(s[f_high]["r"]>0).mean():.1f}%  Exp={s[f_high]["r"].mean():+.3f}R')

print()
print(f'  {"Year":<6} {"All":>5} {"keep":>6} {"drop":>6} {"d20":>5} {"vol>1.3x":>9}')
print('  '+'-'*42)
for yr, g in s.groupby('year'):
    nk = (g['body_ratio']<0.70).sum()
    nd = (g['body_ratio']>=0.70).sum()
    print(f'  {yr:<6} {len(g):>5} {nk:>6} {nd:>6} {(g["brk_dist"]<0.20).sum():>5} {(g["vol_ratio"]>1.30).sum():>9}')

sf = s[f_body].copy().reset_index(drop=True)
f_d20f = sf['brk_dist'] < 0.20
f_volf = sf['vol_ratio'] > 1.30

print()
print('On filtered set (body<0.70 only):')
print(f'  N={len(sf)} ({len(sf)/3.5:.1f}/yr)')
print(f'  dist<20%:       {f_d20f.sum()} ({f_d20f.sum()/3.5:.1f}/yr)  WR={100*(sf[f_d20f]["r"]>0).mean():.1f}%  Exp={sf[f_d20f]["r"].mean():+.3f}R')
print(f'  vol>1.3x:       {f_volf.sum()} ({f_volf.sum()/3.5:.1f}/yr)  WR={100*(sf[f_volf]["r"]>0).mean():.1f}%  Exp={sf[f_volf]["r"].mean():+.3f}R')
print(f'  d20 AND vol:    {(f_d20f&f_volf).sum()} ({(f_d20f&f_volf).sum()/3.5:.1f}/yr)')
print(f'  d20 OR vol:     {(f_d20f|f_volf).sum()} ({(f_d20f|f_volf).sum()/3.5:.1f}/yr)')

def sh(w): return round(w.mean()/w.std()*(len(w)/3.5)**0.5, 2) if w.std()>0 else 0

w_flat = sf['r'].copy().astype(float)
w_v2   = sf['r'].copy().astype(float); w_v2[f_d20f] *= 2.0
w_v3   = sf['r'].copy().astype(float); w_v3[f_d20f|f_volf] *= 2.0

print()
print(f'  flat 1%:           Exp={w_flat.mean():+.3f}R  Sharpe={sh(w_flat):.2f}  Total={w_flat.sum():+.1f}R')
print(f'  d20->2x (V2):      Exp={w_v2.mean():+.3f}R  Sharpe={sh(w_v2):.2f}  Total={w_v2.sum():+.1f}R')
print(f'  (d20|vol)->2x (V3):Exp={w_v3.mean():+.3f}R  Sharpe={sh(w_v3):.2f}  Total={w_v3.sum():+.1f}R')
