"""
Deep-dive sweep on CLOSEBREAK-VOLFILT-M30.
Six angles: breakout strength, body ratio, vol threshold, stop fraction,
trail switch point, day-of-week / OR-range bins.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

def run(cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
    s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    return s

def summary(s, label=''):
    if len(s) == 0:
        return {'label':label,'n':0,'nyr':0,'wr':0,'exp':0,'sharpe':0,'mcl':0,'tot':0}
    s = s.copy()
    s['year'] = s['date'].apply(lambda d: d.year)
    mcl = 0; cur = 0
    for v in s['r']:
        cur = cur+1 if v<0 else 0
        mcl = max(mcl, cur)
    # simple Sharpe: mean/std of daily R (annualised by sqrt(252/freq))
    yr_r = s.groupby('year')['r'].sum()
    nyr  = s.groupby('year').size().mean()
    exp  = s['r'].mean()
    std  = s['r'].std()
    sharpe = (exp / std * np.sqrt(nyr)) if std > 0 else 0
    return {'label':label,'n':len(s),'nyr':round(nyr,1),'wr':round(100*(s['r']>0).mean(),1),
            'exp':round(exp,3),'sharpe':round(sharpe,2),'mcl':mcl,'tot':round(s['r'].sum(),1)}

def print_table(rows, title):
    print(f'\n=== {title} ===')
    print(f'  {"Label":<32} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>7} {"Sharpe":>7} {"MCL":>4} {"Tot R":>7}')
    print('  ' + '-'*78)
    for r in rows:
        print(f'  {r["label"]:<32} {r["n"]:>4} {r["nyr"]:>5.1f} {r["wr"]:>5.1f}% {r["exp"]:>+7.3f} {r["sharpe"]:>7.2f} {r["mcl"]:>4} {r["tot"]:>+7.1f}R')

# ── build base once, add vol ratio + breakout distance ───────────────────────
# We need the raw vol ratios and breakout close distances for the segmentation
base_s = run(BASE)

# also build the unfiltered version to get breakout distances for all trades
with contextlib.redirect_stdout(io.StringIO()):
    s_raw = build_setups(df, {**BASE, 'vol_filter_threshold': None})
s_raw['r'] = s_raw['side'] * (s_raw['exit_price'] - s_raw['entry']) / s_raw['stop_dist']

# attach vol ratios
df2 = df.copy()
df2['_hour'] = df2.index.hour
_or_vol = df2[df2['_hour']==14]['volume'].groupby(df2[df2['_hour']==14].index.date).first()
_or_vol.index = pd.to_datetime(_or_vol.index)
_vol_median = _or_vol.rolling(20).median().shift(1)
_vol_ratio  = (_or_vol / _vol_median)

base_s['day_ts'] = base_s['date'].apply(pd.Timestamp)
base_s['vol_ratio'] = base_s['day_ts'].map(_vol_ratio)

# compute breakout close distance for each trade in base_s
# breakout_dist = (breakout_bar_close - or_high) / or_range  for LONG
#               = (or_low - breakout_bar_close) / or_range   for SHORT
session_hour = 14
brk_closes = {}
for day, day_df in df2.groupby(df2['_date'] if '_date' in df2.columns else df2.index.date):
    day_df2 = df2[df2.index.date == day].sort_index()
    session = day_df2[day_df2['_hour'] >= session_hour]
    if len(session) < 2:
        continue
    or_bar   = session.iloc[0]
    or_high  = or_bar['high']
    or_low   = or_bar['low']
    or_range = or_high - or_low
    if or_range == 0:
        continue
    brk_bar = session.iloc[1]
    if brk_bar['close'] > or_high:
        dist = (brk_bar['close'] - or_high) / or_range
    elif brk_bar['close'] < or_low:
        dist = (or_low - brk_bar['close']) / or_range
    else:
        dist = 0
    brk_closes[pd.Timestamp(day)] = dist

base_s['brk_dist'] = base_s['day_ts'].map(brk_closes)


# ════════════════════════════════════════════════════════════════════
# 1. BREAKOUT CLOSE DISTANCE BINS
# ════════════════════════════════════════════════════════════════════
bins = [(0, 0.05,'<5%'), (0.05,0.10,'5-10%'), (0.10,0.20,'10-20%'),
        (0.20,0.40,'20-40%'), (0.40,99,'≥40%')]
rows = []
for lo, hi, lbl in bins:
    g = base_s[(base_s['brk_dist']>=lo) & (base_s['brk_dist']<hi)]
    rows.append(summary(g, f'Breakout dist {lbl} of OR range'))
print_table(rows, 'BREAKOUT CLOSE DISTANCE  (how far past OR did 14:30 bar close?)')
print('  → "barely through" = small dist, "strong close" = large dist')


# ════════════════════════════════════════════════════════════════════
# 2. OR BODY RATIO THRESHOLD SWEEP
# ════════════════════════════════════════════════════════════════════
rows = []
for thresh in [None, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]:
    lbl = f'body_ratio ≥ {thresh}' if thresh else 'no body filter'
    cfg = {**BASE, 'min_or_body_ratio': thresh}
    rows.append(summary(run(cfg), lbl))
print_table(rows, 'OR BODY RATIO THRESHOLD SWEEP  (current = 0.20)')


# ════════════════════════════════════════════════════════════════════
# 3. VOL FILTER THRESHOLD SWEEP
# ════════════════════════════════════════════════════════════════════
rows = []
for thresh in [None, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
    lbl = f'vol < {thresh}x' if thresh else 'no vol filter'
    cfg = {**BASE, 'vol_filter_threshold': thresh}
    rows.append(summary(run(cfg), lbl))
print_table(rows, 'VOL FILTER THRESHOLD SWEEP  (current = 2.0x)')


# ════════════════════════════════════════════════════════════════════
# 4. STOP FRACTION SWEEP
# ════════════════════════════════════════════════════════════════════
rows = []
for frac in [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
    lbl = f'stop_frac = {int(frac*100)}%  {"← current" if frac==0.35 else ""}'
    cfg = {**BASE, 'close_break_stop_fraction': frac}
    rows.append(summary(run(cfg), lbl))
print_table(rows, 'STOP FRACTION SWEEP  (current = 35%  =  OR_edge + 35%*range)')


# ════════════════════════════════════════════════════════════════════
# 5. TRAIL SWITCH POINT SWEEP
# ════════════════════════════════════════════════════════════════════
rows = []
for switch in [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]:
    lbl = f'tighten at +{switch}R  {"← current" if switch==1.0 else ""}'
    cfg = {**BASE, 'trail_switch_r': switch}
    rows.append(summary(run(cfg), lbl))
print_table(rows, 'TRAIL SWITCH POINT  (1R trail → 0.25R tight, current switch = +1R)')


# ════════════════════════════════════════════════════════════════════
# 6a. DAY OF WEEK
# ════════════════════════════════════════════════════════════════════
days = ['Mon','Tue','Wed','Thu','Fri']
rows = []
for i, name in enumerate(days):
    g = base_s[base_s['weekday']==i]
    rows.append(summary(g, name))
print_table(rows, 'DAY OF WEEK')


# ════════════════════════════════════════════════════════════════════
# 6b. OR RANGE SIZE BINS
# ════════════════════════════════════════════════════════════════════
p25 = base_s['or_range'].quantile(0.25)
p50 = base_s['or_range'].quantile(0.50)
p75 = base_s['or_range'].quantile(0.75)
print(f'\n  OR range percentiles: p25={p25:.0f}  p50={p50:.0f}  p75={p75:.0f} pts')
rows = []
for lo, hi, lbl in [(0,p25,f'<{p25:.0f} (small)'), (p25,p50,f'{p25:.0f}–{p50:.0f}'),
                    (p50,p75,f'{p50:.0f}–{p75:.0f}'), (p75,9999,f'>{p75:.0f} (large)')]:
    g = base_s[(base_s['or_range']>=lo) & (base_s['or_range']<hi)]
    rows.append(summary(g, f'OR range {lbl} pts'))
print_table(rows, 'OR RANGE SIZE BINS')


# ════════════════════════════════════════════════════════════════════
# 6c. LONG vs SHORT per year
# ════════════════════════════════════════════════════════════════════
print('\n=== LONG vs SHORT BY YEAR ===')
print(f'  {"Year":<6} {"LONG N":>7} {"LONG Exp":>9} {"SHORT N":>8} {"SHORT Exp":>10}')
print('  ' + '-'*48)
base_s['year'] = base_s['date'].apply(lambda d: d.year)
for yr, g in base_s.groupby('year'):
    gl = g[g['side']==1]; gs = g[g['side']==-1]
    print(f'  {yr:<6} {len(gl):>7} {gl["r"].mean():>+9.3f}R {len(gs):>8} {gs["r"].mean():>+10.3f}R')
