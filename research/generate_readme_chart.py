"""
Generate equity curve PNG for README. Saves to docs/equity_curve.png.
"""
import io, contextlib, math, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from orb.core import load_mt5_data, build_setups
from orb.configs import BODYSTEP_VOLFILT_M30, CLOSE_BREAKOUT_M30, CLOSEBREAK_VOLFILT_M30

df, _ = load_mt5_data('USTEC','M30',None)
START = 25000; RISK = 0.01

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
brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour']>=14].sort_index()
    if len(sess)<2: continue
    o=sess.iloc[0]; b=sess.iloc[1]; rng=o['high']-o['low']
    if rng==0: continue
    ts=pd.Timestamp(day)
    if   b['close']>o['high']: brk_dist[ts]=(b['close']-o['high'])/rng
    elif b['close']<o['low']:  brk_dist[ts]=(o['low']-b['close'])/rng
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

# buy-and-hold
bh_days = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour']>=14].sort_index()
    if len(sess)==0: continue
    bh_days[pd.Timestamp(day)] = {'open': float(sess.iloc[0]['open']), 'close': float(sess.iloc[-1]['close'])}
bh_sorted = sorted(bh_days.items())
bh_price0 = bh_sorted[0][1]['open']
bh_rows = [{'date': d, 'aum': START*(v['close']/bh_price0)} for d,v in bh_sorted]
curve_bh = pd.DataFrame(bh_rows)

def build_curve(s, rcol='r'):
    aum = START; rows = []
    for _, row in s.sort_values('date').iterrows():
        aum += aum * RISK * row[rcol]
        rows.append({'date': pd.Timestamp(row['date']), 'aum': aum})
    return pd.DataFrame(rows)

c_bs = build_curve(s_bs)
c_w1 = build_curve(s_w1)
c_vf = build_curve(s_vf)
c_v4 = build_curve(s_v4, 'r_sized')
c_bh = curve_bh.copy(); c_bh['date'] = pd.to_datetime(c_bh['date'])

# ── trim to 2023+ and normalise BH to $25k at 2023-01-01 ────────────
START_DATE = pd.Timestamp('2023-01-01')
for c in [c_bs, c_w1, c_vf, c_v4]:
    c.drop(c[c['date'] < START_DATE].index, inplace=True)
    c.reset_index(drop=True, inplace=True)

c_bh = c_bh[c_bh['date'] >= START_DATE].reset_index(drop=True)
bh_scale = START / c_bh['aum'].iloc[0]
c_bh['aum'] = c_bh['aum'] * bh_scale

# ── plot ──────────────────────────────────────────────────────────────
DARK  = '#0d1117'
GRID  = '#21262d'
TEXT  = '#e6edf3'
MUTED = '#8b949e'

COLORS = {
    'BS': '#3b82f6',   # blue
    'V4': '#ef4444',   # red
    'W1': '#a855f7',   # purple
    'VF': '#10b981',   # green
    'BH': '#6b7280',   # gray
}

fig, axes = plt.subplots(2, 1, figsize=(12, 8),
    gridspec_kw={'height_ratios': [3, 1], 'hspace': 0.08})
fig.patch.set_facecolor(DARK)

ax = axes[0]
ax2 = axes[1]
for a in [ax, ax2]:
    a.set_facecolor(DARK)
    a.tick_params(colors=MUTED, labelsize=9)
    for spine in a.spines.values(): spine.set_color(GRID)
    a.yaxis.label.set_color(TEXT)
    a.xaxis.label.set_color(TEXT)

# Main equity curves
for c, key, lbl, lw, ls in [
    (c_bh, 'BH', 'Buy & Hold (USTEC)',       1.2, (4,3)),
    (c_w1, 'W1', 'CLOSEBREAK-W1',            1.5, (2,2)),
    (c_vf, 'VF', 'CLOSEBREAK-VOLFILT',       1.5, []),
    (c_v4, 'V4', 'CLOSEBREAK-VOLFILT-V4A',   2.0, []),
    (c_bs, 'BS', 'BODYSTEP-VOLFILT',         2.2, []),
]:
    kw = dict(color=COLORS[key], lw=lw, label=lbl)
    if ls: kw['dashes'] = ls
    ax.plot(c['date'], c['aum'], **kw)

ax.set_yscale('log')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(
    lambda v,_: f'${v/1e3:.0f}k' if v<1e6 else f'${v/1e6:.1f}M'))
ax.set_ylabel('Account Value (log scale)', color=TEXT, fontsize=10)
ax.grid(True, color=GRID, lw=0.5, alpha=0.8)
ax.set_title('USTEC ORB — All Arms vs Buy & Hold  |  $25k start, 1% base risk, 2023–2026',
             color=TEXT, fontsize=12, pad=12, fontweight='bold')

# Year separators
for yr in [2024, 2025, 2026]:
    xv = pd.Timestamp(f'{yr}-01-01')
    ax.axvline(xv, color=GRID, lw=1, ls='--', alpha=0.6)
    ax.text(xv, 23000, f' {yr}', color=MUTED, fontsize=8, va='bottom')

# End-value annotations — placed inside plot to the left of the right edge
x_end = c_bs['date'].iloc[-1]
for c, key, end_lbl in [
    (c_bs,'BS','BODYSTEP'), (c_v4,'V4','V4A'),
    (c_w1,'W1','W1'),       (c_vf,'VF','VOLFILT'), (c_bh,'BH','B&H'),
]:
    end_val = c['aum'].iloc[-1]
    pct = (end_val/START-1)*100
    ax.text(x_end, end_val, f'  ${end_val/1e3:.0f}k (+{pct:.0f}%)',
            color=COLORS[key], fontsize=8, va='center', fontweight='bold')

# Legend
handles = [
    mpatches.Patch(color=COLORS['BS'], label=f'BODYSTEP-VOLFILT  (Sharpe 3.89, {113:.0f}tr/yr)'),
    mpatches.Patch(color=COLORS['V4'], label=f'CLOSEBREAK-VOLFILT-V4A  (Sharpe 3.56, 57tr/yr, 2% on signal)'),
    mpatches.Patch(color=COLORS['W1'], label=f'CLOSEBREAK-W1  (Sharpe 5.31, 73tr/yr)'),
    mpatches.Patch(color=COLORS['VF'], label=f'CLOSEBREAK-VOLFILT  (Sharpe 6.45, 49tr/yr)'),
    mpatches.Patch(color=COLORS['BH'], label='Buy & Hold USTEC (normalized to $25k)'),
]
ax.legend(handles=handles, loc='upper left', framealpha=0.15,
          facecolor=DARK, edgecolor=GRID, labelcolor=TEXT, fontsize=8.5)

# ── Bottom panel: drawdown ────────────────────────────────────────────
def drawdown_series(c):
    v = c['aum'].values
    peak = np.maximum.accumulate(v)
    return c['date'].values, (v - peak) / peak * 100

for c, key in [(c_bs,'BS'),(c_v4,'V4'),(c_w1,'W1'),(c_vf,'VF')]:
    dates, dd = drawdown_series(c)
    ax2.fill_between(dates, dd, 0, alpha=0.35, color=COLORS[key])
    ax2.plot(dates, dd, color=COLORS[key], lw=0.8, alpha=0.7)

ax2.set_ylabel('Drawdown %', color=TEXT, fontsize=9)
ax2.grid(True, color=GRID, lw=0.5, alpha=0.8)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f'{v:.0f}%'))
ax2.set_xlim(ax.get_xlim())

# share x
ax.set_xticklabels([])
ax2.tick_params(axis='x', colors=MUTED, labelsize=9)

plt.tight_layout()

import os
out = os.path.join(os.path.dirname(__file__), '..', 'docs', 'equity_curve.png')
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=DARK)
print(f'Saved: {os.path.abspath(out)}')
