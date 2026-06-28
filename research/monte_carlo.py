"""
Monte Carlo simulation on all 4 live arms.
Bootstrap from actual trade returns, 5000 paths, 3 years forward.
Outputs JSON for visualization.
"""
import io, contextlib, json, math, numpy as np, pandas as pd
from orb.core import load_mt5_data, build_setups
from orb.configs import BODYSTEP_VOLFILT_M30, CLOSE_BREAKOUT_M30, CLOSEBREAK_VOLFILT_M30

df, _ = load_mt5_data('USTEC','M30',None)
NYR = 3.5; START = 25000; RISK = 0.01; N_PATHS = 5000; FWD_YRS = 3
rng = np.random.default_rng(42)

def qbuild(cfg_base):
    cfg = {**cfg_base, 'start_date': None}
    with contextlib.redirect_stdout(io.StringIO()):
        s = build_setups(df, cfg)
    s['r'] = s['side']*(s['exit_price']-s['entry'])/s['stop_dist']
    return s

s_bs = qbuild(BODYSTEP_VOLFILT_M30)
s_w1 = qbuild(CLOSE_BREAKOUT_M30)
s_vf = qbuild(CLOSEBREAK_VOLFILT_M30)

# V4A
df2 = df.copy(); df2['_hour'] = df2.index.hour
ob = df2[df2['_hour']==14]
_or_op  = ob.groupby(ob.index.date)['open'].first()
_or_cl  = ob.groupby(ob.index.date)['close'].first()
_or_vol = ob.groupby(ob.index.date)['volume'].first()
for x in [_or_op,_or_cl,_or_vol]: x.index = pd.to_datetime(x.index)
_or_ret    = (_or_cl-_or_op)/_or_op
_vol_ratio = _or_vol/_or_vol.rolling(20).median().shift(1)
_rvol      = _or_ret.rolling(20).std().shift(1)*np.sqrt(252)*100
brk_dist={}
for day,ddf in df2.groupby(df2.index.date):
    sess=ddf[ddf['_hour']>=14].sort_index()
    if len(sess)<2: continue
    o=sess.iloc[0]; b=sess.iloc[1]; rng2=o['high']-o['low']
    if rng2==0: continue
    ts=pd.Timestamp(day)
    if   b['close']>o['high']: brk_dist[ts]=(b['close']-o['high'])/rng2
    elif b['close']<o['low']:  brk_dist[ts]=(o['low']-b['close'])/rng2
    else:                      brk_dist[ts]=0.0

s_v4 = s_vf.copy()
s_v4['day_ts']   = s_v4['date'].apply(pd.Timestamp)
s_v4['brk_dist'] = s_v4['day_ts'].map(brk_dist)
s_v4['vol_ratio']= s_v4['day_ts'].map(_vol_ratio.to_dict())
s_v4['rvol']     = s_v4['day_ts'].map(_rvol.to_dict())
s_v4 = s_v4.dropna(subset=['brk_dist','vol_ratio','rvol']).reset_index(drop=True)
RVOL_Q1 = s_v4['rvol'].quantile(0.25)
flag = (s_v4['brk_dist']<0.20)|(s_v4['vol_ratio']>1.30)|(s_v4['rvol']<RVOL_Q1)
s_v4['r_sized'] = s_v4['r'].copy()
s_v4.loc[flag,'r_sized'] *= 2.0

ARMS = [
    ('BODYSTEP-VOLFILT',     s_bs['r'].values,       '#3b82f6'),
    ('CLOSEBREAK-W1',        s_w1['r'].values,       '#a855f7'),
    ('CLOSEBREAK-VOLFILT',   s_vf['r'].values,       '#10b981'),
    ('CLOSEBREAK-V4A',       s_v4['r_sized'].values, '#ef4444'),
]

def run_mc(returns, n_trades_per_yr, n_paths, fwd_yrs, risk, start):
    """Bootstrap MC. Returns dict with percentile paths + stats."""
    n_trades = round(n_trades_per_yr * fwd_yrs)
    paths = np.ones((n_paths, n_trades + 1)) * start

    for p in range(n_paths):
        aum = start
        sample = rng.choice(returns, size=n_trades, replace=True)
        for i, r in enumerate(sample):
            aum = aum * (1 + risk * r)
            paths[p, i+1] = aum

    # compute percentiles at each step
    pcts = [5, 25, 50, 75, 95]
    bands = {str(p): np.percentile(paths, p, axis=0).tolist() for p in pcts}

    # final distribution stats
    finals = paths[:, -1]
    # max drawdown per path
    maxdds = []
    for p in range(n_paths):
        curve = paths[p]
        peak = np.maximum.accumulate(curve)
        dd = (curve - peak) / peak * 100
        maxdds.append(dd.min())
    maxdds = np.array(maxdds)

    # ruin = account drops >20%, >30%, >50% from start at any point
    ruin_20 = np.mean(maxdds < -20)
    ruin_30 = np.mean(maxdds < -30)
    ruin_50 = np.mean(maxdds < -50)

    return dict(
        bands=bands,
        n_steps=n_trades + 1,
        steps_per_yr=n_trades_per_yr,
        finals=dict(
            p5=float(np.percentile(finals,5)),
            p25=float(np.percentile(finals,25)),
            p50=float(np.percentile(finals,50)),
            p75=float(np.percentile(finals,75)),
            p95=float(np.percentile(finals,95)),
            mean=float(finals.mean()),
            pct_above_start=float((finals>start).mean()*100),
        ),
        maxdd=dict(
            p5=float(np.percentile(maxdds,5)),
            p25=float(np.percentile(maxdds,25)),
            p50=float(np.percentile(maxdds,50)),
            p75=float(np.percentile(maxdds,75)),
            p95=float(np.percentile(maxdds,95)),
            ruin_20=float(ruin_20*100),
            ruin_30=float(ruin_30*100),
            ruin_50=float(ruin_50*100),
        ),
        hist_finals=[round(v) for v in finals.tolist()],
        hist_maxdd=[round(v,1) for v in maxdds.tolist()],
    )

out = {'arms': [], 'start': START, 'n_paths': N_PATHS, 'fwd_yrs': FWD_YRS}
for label, returns, color in ARMS:
    n_yr = len(returns) / NYR
    print(f'  Running {label} ({n_yr:.0f} tr/yr, {round(n_yr*FWD_YRS)} trades/path)...')
    mc = run_mc(returns, n_yr, N_PATHS, FWD_YRS, RISK, START)
    out['arms'].append(dict(label=label, color=color, nyr=round(n_yr,1),
                             exp=float(returns.mean()), std=float(returns.std()),
                             **mc))

import os
path = os.path.join(os.path.dirname(__file__), '..', 'equity_curve_out.json')
# save separately
mc_path = os.path.join(os.path.dirname(__file__), '..', 'mc_out.json')
with open(mc_path, 'w') as f:
    json.dump(out, f)
print(f'Saved: {os.path.abspath(mc_path)}')
