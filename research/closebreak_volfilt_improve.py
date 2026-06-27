"""
Improvement search on CLOSEBREAK-VOLFILT-M30.
Angle 1: counter-OR vs aligned breakout direction
Angle 2: breakout bar strength (margin + body ratio)
Angle 3: Thursday exclusion
Angle 4: volatility regime (skip low-ATR days)
Angle 5: combined best filters
"""
import sys, io, contextlib, re
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

def run(cfg, label):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=label, cfg=cfg)
    out = buf.getvalue()
    s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    s['year'] = s['date'].apply(lambda d: d.year)
    r = {'label': label, 'n': len(s)}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'sharpe': float(m.group(1)), 'mdd': float(m.group(2))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'Sharpe=([\d.-]+)', line)
            if m: r['oos_sharpe'] = float(m.group(1))
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
        if 'WARNING' in line: r['frag'] = 'FRAGILE'
        if 'Concentration check passed' in line: r['frag'] = 'ok'
    if len(s):
        mcl = 0; cur = 0
        for v in s['r']:
            cur = cur+1 if v < 0 else 0; mcl = max(mcl, cur)
        r.update({
            'nyr': round(s.groupby('year').size().mean(), 1),
            'wr':  round(100*(s['r'] > 0).mean(), 1),
            'exp': round(s['r'].mean(), 3),
            'mcl': mcl,
            'tot': round(s['r'].sum(), 1),
            's':   s,
        })
    return r

def print_table(rows, title):
    print(f'\n=== {title} ===')
    print(f'  {"Label":<38} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>7} {"Sharpe":>7} {"OOS Sh":>7} {"MaxDD%":>7} {"MCL":>4} {"Rand%":>6} {"Conc"}')
    print('  ' + '-'*98)
    for r in rows:
        if r.get('n', 0) == 0:
            print(f'  {r["label"]:<38} no trades')
            continue
        print(f'  {r["label"]:<38} {r.get("n",0):>4} {r.get("nyr",0):>5.1f} '
              f'{r.get("wr",0):>5.1f}% {r.get("exp",0):>+7.3f} '
              f'{r.get("sharpe",0):>7.2f} {r.get("oos_sharpe",0):>7.2f} '
              f'{r.get("mdd",0):>6.1f}% {r.get("mcl",0):>4} '
              f'{r.get("rand",0):>5.1f}% {r.get("frag","-")}')

def yr_row(rows, title):
    print(f'\n  Year-by-year ({title}):')
    all_years = sorted({y for r in rows for y in (r['s']['year'].unique() if 's' in r else [])})
    W = max(len(r['label']) for r in rows if 's' in r)
    print(f'  {"Year":<6}' + ''.join(f'  {r["label"][:22]:>22}' for r in rows if 's' in r))
    print('  ' + '-'*(8 + 24*len([r for r in rows if 's' in r])))
    for yr in all_years:
        row = f'  {yr:<6}'
        for r in rows:
            if 's' not in r: continue
            g = r['s'][r['s']['year']==yr]
            c = f'{g["r"].mean():+.3f}R/{len(g)}' if len(g) else '-'
            row += f'  {c:>22}'
        print(row)

# ════════════════════════════════════════════════════════════════════
# BASELINE
# ════════════════════════════════════════════════════════════════════
base_r = run(BASE, 'BASE (current)')

# ════════════════════════════════════════════════════════════════════
# ANGLE 1: Counter-OR vs Aligned breakout
# In CLOSEBREAK, side = breakout_side (ignores OR direction)
# Aligned = OR bar direction matches breakout direction
# Counter = OR bar bullish but 14:30 closes below OR low (or vice versa)
# We detect this by checking each trade in base setup
# ════════════════════════════════════════════════════════════════════

# Build with no filter to get all trades, then segment
with contextlib.redirect_stdout(io.StringIO()):
    s_all = build_setups(df, BASE)
s_all['r'] = s_all['side'] * (s_all['exit_price'] - s_all['entry']) / s_all['stop_dist']

# compute OR direction per day
df2 = df.copy(); df2['_hour'] = df2.index.hour
sh = 14
or_dir = {}
for day, ddf in df2.groupby(df2.index.date):
    s = ddf[ddf['_hour'] >= sh].sort_index()
    if len(s) < 1: continue
    ob = s.iloc[0]
    d = 1 if ob['close'] > ob['open'] else (-1 if ob['close'] < ob['open'] else 0)
    or_dir[pd.Timestamp(day)] = d

s_all['day_ts'] = s_all['date'].apply(pd.Timestamp)
s_all['or_dir'] = s_all['day_ts'].map(or_dir)
s_all['aligned'] = s_all['side'] == s_all['or_dir']

aligned = s_all[s_all['aligned']]
counter = s_all[~s_all['aligned']]
aligned['year'] = aligned['date'].apply(lambda d: d.year)
counter['year'] = counter['date'].apply(lambda d: d.year)

print('\n=== ANGLE 1: ALIGNED vs COUNTER-OR BREAKOUT ===')
print(f'  {"Group":<20}  {"N":>4}  {"Win%":>6}  {"Exp R":>7}  {"Total R":>8}')
print('  ' + '-'*52)
for lbl, g in [('Aligned (OR+break same dir)', aligned), ('Counter (breaks opposite OR)', counter)]:
    if len(g):
        print(f'  {lbl:<28}  {len(g):>4}  {100*(g["r"]>0).mean():>5.1f}%  {g["r"].mean():>+7.3f}  {g["r"].sum():>+8.1f}R')

print(f'\n  Year-by-year:')
print(f'  {"Year":<6}  {"Aligned Exp/N":>18}  {"Counter Exp/N":>18}')
print('  ' + '-'*46)
for yr in sorted(s_all['date'].apply(lambda d: d.year).unique()):
    ga = aligned[aligned['year']==yr]; gc = counter[counter['year']==yr]
    ca = f'{ga["r"].mean():+.3f}R/{len(ga)}' if len(ga) else '-'
    cc = f'{gc["r"].mean():+.3f}R/{len(gc)}' if len(gc) else '-'
    print(f'  {yr:<6}  {ca:>18}  {cc:>18}')

# ════════════════════════════════════════════════════════════════════
# ANGLE 2: BREAKOUT BAR STRENGTH
# min_breakout_margin: close must be >= N% of OR range past OR edge
# min_breakout_body_ratio: breakout bar body/range
# ════════════════════════════════════════════════════════════════════
rows2 = [base_r]
# margin sweep: close must be X% of or_range past OR
for pct in [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]:
    # min_breakout_margin is in price points — need to pass OR range × pct
    # but it's absolute points; we need to handle per-trade
    # Use min_breakout_body_ratio instead which is in config
    pass

# breakout bar body ratio
for brat in [0.20, 0.30, 0.40, 0.50, 0.60]:
    cfg = {**BASE, 'min_breakout_body_ratio': brat}
    rows2.append(run(cfg, f'brk_body_ratio ≥ {brat}'))

print_table(rows2, 'ANGLE 2a: BREAKOUT BAR BODY RATIO  (require strong 14:30 bar)')

# breakout close distance as filter — compute per day and filter post-hoc
df2['_date'] = df2.index.date
brk_dist = {}
for day, ddf in df2.groupby('_date'):
    s = ddf[ddf['_hour'] >= sh].sort_index()
    if len(s) < 2: continue
    ob = s.iloc[0]; b1 = s.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    if b1['close'] > ob['high']:
        dist = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        dist = (ob['low'] - b1['close']) / or_range
    else:
        dist = 0.0
    brk_dist[pd.Timestamp(day)] = dist

s_all['brk_dist'] = s_all['day_ts'].map(brk_dist)

print('\n=== ANGLE 2b: BREAKOUT CLOSE DISTANCE FILTER (manual segmentation) ===')
print(f'  {"Threshold":<28}  {"N":>4}  {"Win%":>6}  {"Exp R":>7}  {"Total R":>8}  note')
print('  ' + '-'*68)
thresholds = [(None, None, 'all (baseline)'),
              (None, 0.10, 'dist < 10% (barely through)'),
              (None, 0.20, 'dist < 20%'),
              (0.10, None, 'dist ≥ 10%'),
              (0.20, None, 'dist ≥ 20% (strong close)'),
              (0.30, None, 'dist ≥ 30%')]
for lo, hi, lbl in thresholds:
    g = s_all.copy()
    if lo is not None: g = g[g['brk_dist'] >= lo]
    if hi is not None: g = g[g['brk_dist'] < hi]
    if len(g) == 0: continue
    print(f'  {lbl:<28}  {len(g):>4}  {100*(g["r"]>0).mean():>5.1f}%  {g["r"].mean():>+7.3f}  {g["r"].sum():>+8.1f}R')

# ════════════════════════════════════════════════════════════════════
# ANGLE 3: DAY-OF-WEEK EXCLUSIONS
# ════════════════════════════════════════════════════════════════════
rows3 = [base_r]

# skip individual days
for skip_day, name in [(3,'skip Thu'), (2,'skip Wed'), (2,'skip Wed+Thu')]:
    pass

# individual day exclusions
for skip_wd, skip_name in [(3,'skip Thu'), (2,'skip Wed'), (1,'skip Tue — sanity check')]:
    g = s_all[s_all['date'].apply(lambda d: pd.Timestamp(d).weekday()) != skip_wd]
    g = g.copy(); g['year'] = g['date'].apply(lambda d: d.year)
    mcl=0; cur=0
    for v in g['r']:
        cur=cur+1 if v<0 else 0; mcl=max(mcl,cur)
    rows3.append({'label': skip_name, 'n': len(g),
                  'nyr': round(g.groupby('year').size().mean(),1),
                  'wr': round(100*(g['r']>0).mean(),1),
                  'exp': round(g['r'].mean(),3),
                  'tot': round(g['r'].sum(),1),
                  'mcl': mcl, 's': g,
                  'sharpe': 0, 'oos_sharpe': 0, 'mdd': 0, 'rand': 0})

# skip Thu+Wed combined
g = s_all[s_all['date'].apply(lambda d: pd.Timestamp(d).weekday()) < 3]
g = g.copy(); g['year'] = g['date'].apply(lambda d: d.year)
mcl=0; cur=0
for v in g['r']:
    cur=cur+1 if v<0 else 0; mcl=max(mcl,cur)
rows3.append({'label': 'Mon+Tue+Wed only (skip Thu+Fri)', 'n': len(g),
              'nyr': round(g.groupby('year').size().mean(),1),
              'wr': round(100*(g['r']>0).mean(),1),
              'exp': round(g['r'].mean(),3),
              'tot': round(g['r'].sum(),1),
              'mcl': mcl, 's': g,
              'sharpe': 0, 'oos_sharpe': 0, 'mdd': 0, 'rand': 0})

print('\n=== ANGLE 3: DAY-OF-WEEK EXCLUSIONS ===')
print(f'  {"Group":<36}  {"N":>4}  {"N/yr":>5}  {"Win%":>6}  {"Exp R":>7}  {"Total R":>8}  {"MCL":>4}')
print('  ' + '-'*78)
for r in rows3:
    print(f'  {r["label"]:<36}  {r.get("n",0):>4}  {r.get("nyr",0):>5.1f}  '
          f'{r.get("wr",0):>5.1f}%  {r.get("exp",0):>+7.3f}  {r.get("tot",0):>+8.1f}R  {r.get("mcl",0):>4}')

# run skip-Thu through full analyzer
print('\n  Skip Thursday — full validation:')
cfg_nothu = {**BASE, 'start_date': None}
s_nothu = s_all[s_all['date'].apply(lambda d: pd.Timestamp(d).weekday()) != 3].copy()
# can't call analyze() directly with pre-filtered setups easily; report the manual stats above

# ════════════════════════════════════════════════════════════════════
# ANGLE 4: VOLATILITY REGIME (5-day ATR of OR bar range)
# Skip if OR range < X% of rolling 5-day median OR range
# ════════════════════════════════════════════════════════════════════
df3 = df2.copy()
or_ranges = {}
for day, ddf in df3.groupby('_date'):
    s = ddf[ddf['_hour'] >= sh].sort_index()
    if len(s) < 1: continue
    ob = s.iloc[0]
    or_ranges[pd.Timestamp(day)] = ob['high'] - ob['low']

or_range_s = pd.Series(or_ranges).sort_index()
roll5_med  = or_range_s.rolling(5).median().shift(1)
rel_range  = (or_range_s / roll5_med)
s_all['rel_range'] = s_all['day_ts'].map(rel_range.to_dict())

print('\n=== ANGLE 4: OR RANGE RELATIVE TO 5-DAY MEDIAN (regime filter) ===')
print(f'  {"Filter":<35}  {"N":>4}  {"Win%":>6}  {"Exp R":>7}  {"Total R":>8}')
print('  ' + '-'*65)
for lo, hi, lbl in [
    (None, None, 'all (baseline)'),
    (0.8,  None, 'rel_range ≥ 0.8 (normal+high vol)'),
    (1.0,  None, 'rel_range ≥ 1.0 (above-median vol day)'),
    (1.2,  None, 'rel_range ≥ 1.2 (high vol day)'),
    (None, 0.8,  'rel_range < 0.8 (low vol = compressed)'),
    (0.5,  1.5,  '0.5 ≤ rel_range < 1.5 (normal vol band)'),
]:
    g = s_all.dropna(subset=['rel_range'])
    if lo: g = g[g['rel_range'] >= lo]
    if hi: g = g[g['rel_range'] < hi]
    if len(g) == 0: continue
    print(f'  {lbl:<35}  {len(g):>4}  {100*(g["r"]>0).mean():>5.1f}%  {g["r"].mean():>+7.3f}  {g["r"].sum():>+8.1f}R')

# ════════════════════════════════════════════════════════════════════
# ANGLE 5: COMBINED — aligned only + skip Thu + brk_dist < 20%
# ════════════════════════════════════════════════════════════════════
print('\n=== ANGLE 5: COMBINED FILTERS (manual, no re-fit) ===')
print(f'  {"Filter combo":<45}  {"N":>4}  {"N/yr":>5}  {"Win%":>6}  {"Exp R":>7}  {"Total R":>8}')
print('  ' + '-'*82)
combos = [
    ('base', lambda g: g),
    ('+ aligned only', lambda g: g[g['aligned']]),
    ('+ skip Thu', lambda g: g[g['date'].apply(lambda d: pd.Timestamp(d).weekday()) != 3]),
    ('+ aligned + skip Thu', lambda g: g[g['aligned'] & (g['date'].apply(lambda d: pd.Timestamp(d).weekday()) != 3)]),
    ('+ aligned + skip Thu + brk<20%', lambda g: g[g['aligned'] & (g['date'].apply(lambda d: pd.Timestamp(d).weekday()) != 3) & (g['brk_dist'] < 0.20)]),
]
s_base = s_all.copy()
s_base['year'] = s_base['date'].apply(lambda d: d.year)
for lbl, fn in combos:
    g = fn(s_base)
    g = g.copy()
    if 'year' not in g.columns: g['year'] = g['date'].apply(lambda d: d.year)
    nyr = g.groupby('year').size().mean() if len(g) else 0
    print(f'  {lbl:<45}  {len(g):>4}  {nyr:>5.1f}  {100*(g["r"]>0).mean():>5.1f}%  {g["r"].mean():>+7.3f}  {g["r"].sum():>+8.1f}R')
