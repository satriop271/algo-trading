"""Diagnostic: why does BODYSTEP end higher than V4A?"""
import io, contextlib, numpy as np, pandas as pd
from orb.core import load_mt5_data, build_setups
from orb.configs import BODYSTEP_VOLFILT_M30, CLOSEBREAK_VOLFILT_M30

df, _ = load_mt5_data('USTEC','M30',None)
NYR = 3.5; START = 25000; RISK = 0.01

def quiet_build(cfg_base):
    cfg = {**cfg_base, 'start_date': None}
    with contextlib.redirect_stdout(io.StringIO()):
        s = build_setups(df, cfg)
    s['r'] = s['side']*(s['exit_price']-s['entry'])/s['stop_dist']
    return s

s_bs = quiet_build(BODYSTEP_VOLFILT_M30)
s_vf = quiet_build(CLOSEBREAK_VOLFILT_M30)

# V4A features
df2 = df.copy(); df2['_hour'] = df2.index.hour
or_bars = df2[df2['_hour']==14]
_or_op  = or_bars.groupby(or_bars.index.date)['open'].first()
_or_cl  = or_bars.groupby(or_bars.index.date)['close'].first()
_or_vol = or_bars.groupby(or_bars.index.date)['volume'].first()
for x in [_or_op,_or_cl,_or_vol]: x.index = pd.to_datetime(x.index)
_or_ret    = (_or_cl - _or_op)/_or_op
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)
_rvol      = _or_ret.rolling(20).std().shift(1) * np.sqrt(252) * 100

brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour']>=14].sort_index()
    if len(sess)<2: continue
    ob=sess.iloc[0]; b1=sess.iloc[1]; rng=ob['high']-ob['low']
    if rng==0: continue
    ts=pd.Timestamp(day)
    if   b1['close']>ob['high']: brk_dist[ts]=(b1['close']-ob['high'])/rng
    elif b1['close']<ob['low']:  brk_dist[ts]=(ob['low']-b1['close'])/rng
    else:                        brk_dist[ts]=0.0

s_v4 = s_vf.copy()
s_v4['day_ts']   = s_v4['date'].apply(pd.Timestamp)
s_v4['brk_dist'] = s_v4['day_ts'].map(brk_dist)
s_v4['vol_ratio']= s_v4['day_ts'].map(_vol_ratio.to_dict())
s_v4['rvol']     = s_v4['day_ts'].map(_rvol.to_dict())
n_before = len(s_v4)
s_v4 = s_v4.dropna(subset=['brk_dist','vol_ratio','rvol']).reset_index(drop=True)
n_dropped = n_before - len(s_v4)
RVOL_Q1 = s_v4['rvol'].quantile(0.25)
flag = (s_v4['brk_dist']<0.20)|(s_v4['vol_ratio']>1.30)|(s_v4['rvol']<RVOL_Q1)
s_v4['r_sized'] = s_v4['r'].copy()
s_v4.loc[flag,'r_sized'] *= 2.0

def curve_end(s, rcol='r'):
    aum=START
    for r in s.sort_values('date')[rcol]: aum += aum*RISK*r
    return aum

end_bs = curve_end(s_bs)
end_vf = curve_end(s_vf)
end_v4 = curve_end(s_v4,'r_sized')

print('=== BODYSTEP vs V4A Diagnostic ===')
print(f'BODYSTEP:  {len(s_bs)} trades ({len(s_bs)/NYR:.1f}/yr)  exp={s_bs["r"].mean():+.3f}R  total={s_bs["r"].sum():+.1f}R  end=${end_bs:,.0f}')
print(f'VOLFILT:   {len(s_vf)} trades ({len(s_vf)/NYR:.1f}/yr)  exp={s_vf["r"].mean():+.3f}R  total={s_vf["r"].sum():+.1f}R  end=${end_vf:,.0f}')
print(f'V4A:       {len(s_v4)} trades ({len(s_v4)/NYR:.1f}/yr)  exp(sized)={s_v4["r_sized"].mean():+.3f}R  total(sized)={s_v4["r_sized"].sum():+.1f}R  end=${end_v4:,.0f}')
print(f'  warmup dropped: {n_dropped}  boosted: {flag.sum()} ({flag.sum()/NYR:.1f}/yr)  RVOL_Q1={RVOL_Q1:.2f}%')
print(f'  risk-units/yr: {(flag.sum()*2+(~flag).sum())/NYR:.1f}')

print()
print('Year-by-year:')
print(f'  {"Year":4}  {"BS N":>5} {"BS R":>8}  {"VF N":>5} {"VF R":>8}  {"V4N":>5} {"V4R(sized)":>12}')
s_bs['yr'] = s_bs['date'].apply(lambda d: d.year)
s_vf['yr'] = s_vf['date'].apply(lambda d: d.year)
s_v4['yr'] = s_v4['date'].apply(lambda d: d.year)
for yr in sorted(set(s_bs['yr'])|set(s_vf['yr'])):
    bs = s_bs[s_bs['yr']==yr]; vf = s_vf[s_vf['yr']==yr]; v4 = s_v4[s_v4['yr']==yr]
    print(f'  {yr}  {len(bs):>5} {bs["r"].sum():>+8.2f}R  '
          f'{len(vf):>5} {vf["r"].sum():>+8.2f}R  '
          f'{len(v4):>5} {v4["r_sized"].sum():>+12.2f}R')

print()
print('V4A: top 5 trades by r_sized:')
top5 = s_v4.nlargest(5,'r_sized')[['date','r','r_sized','brk_dist','vol_ratio','rvol']]
for _,row in top5.iterrows():
    print(f'  {row["date"]}  r={row["r"]:+.2f}R  sized={row["r_sized"]:+.2f}R  dist={row["brk_dist"]:.2f}  vol={row["vol_ratio"]:.2f}x  rvol={row["rvol"]:.2f}%')
print()
print('BODYSTEP: top 5 trades:')
top5b = s_bs.nlargest(5,'r')[['date','r']]
for _,row in top5b.iterrows():
    print(f'  {row["date"]}  r={row["r"]:+.2f}R')
