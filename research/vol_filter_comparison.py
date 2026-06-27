"""Clean head-to-head: with vs without volume filter."""
import sys, io, contextlib, re, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))
BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

raw = df[df.index.hour == 14].copy()
raw['date'] = raw.index.date
or_vol = pd.Series(raw.groupby('date')['volume'].first().values,
                   index=pd.to_datetime(raw.groupby('date').first().index))
vol_20d_med = or_vol.rolling(20).median().shift(1)
vol_ratio   = or_vol / vol_20d_med

def attach(s):
    s = s.copy()
    s['date_ts'] = pd.to_datetime(s['date'])
    s['vol_ratio'] = s['date_ts'].map(vol_ratio)
    s['outcome_r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    return s.dropna(subset=['vol_ratio'])

def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr': float(m.group(1)), 'sharpe': float(m.group(2)),
                            'mdd': float(m.group(3)), 'n': int(m.group(4))})
        if 'Win rate' in line:
            m = re.search(r'Win rate: ([\d.]+)%.*Expect: ([+-]?[\d.]+).*Max consec losses: (\d+)', line)
            if m: r.update({'wr': float(m.group(1)), 'expect': float(m.group(2)), 'mcl': int(m.group(3))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%', line)
            if m: r.update({'oos_cagr': float(m.group(1)), 'oos_sharpe': float(m.group(2)),
                            'oos_mdd': float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
        if 'WARNING' in line: r['frag'] = 'fragile'
        if 'Concentration check passed' in line: r['frag'] = 'ok'
    return r

def run(label, sf, base_cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze(sf, df, sc, label=label, cfg=base_cfg)
    return parse(buf.getvalue())

cases = [
    ('BODYSTEP',   BODYSTEP,   1.5),
    ('CLOSEBREAK', CLOSEBREAK, 2.0),
]

for base_name, base_cfg, thresh in cases:
    all_s = attach(build_setups(df, base_cfg))
    filt  = all_s[all_s['vol_ratio'] < thresh]
    drop  = all_s[all_s['vol_ratio'] >= thresh]

    r_all  = run(f'{base_name} no filter', all_s,  base_cfg)
    r_filt = run(f'{base_name} vol<{thresh}x', filt, base_cfg)

    print()
    print('=' * 62)
    print(f'  {base_name}')
    print('=' * 62)
    print(f'  {"Metric":>28}  {"No filter":>12}  {"Vol filter":>12}  {"Delta":>10}')
    print('-' * 68)

    def delta(key, fmt='+.1f', scale=1, suffix=''):
        a = r_all.get(key, 0) * scale
        b = r_filt.get(key, 0) * scale
        d = b - a
        fa = f'{a:{fmt}}{suffix}'
        fb = f'{b:{fmt}}{suffix}'
        fd = f'{d:+.1f}{suffix}'
        return fa, fb, fd

    rows = [
        ('Trades (N)',           'n',          '.0f',  1,  ''),
        ('Trades filtered out',  None,         None,   1,  ''),
        ('CAGR',                 'cagr',       '.1f',  1,  '%'),
        ('Sharpe',               'sharpe',     '.3f',  1,  ''),
        ('Max Drawdown',         'mdd',        '.1f',  1,  '%'),
        ('OOS CAGR',             'oos_cagr',   '.1f',  1,  '%'),
        ('OOS Sharpe',           'oos_sharpe', '.3f',  1,  ''),
        ('OOS MaxDD',            'oos_mdd',    '.1f',  1,  '%'),
        ('Win rate',             'wr',         '.1f',  1,  '%'),
        ('Expectancy (R)',        'expect',     '+.3f', 1,  ''),
        ('Max consec losses',    'mcl',        '.0f',  1,  ''),
        ('Random beat',          'rand',       '.1f',  1,  '%'),
        ('Concentration',        'frag',       None,   1,  ''),
    ]

    for label_r, key, fmt, scale, suffix in rows:
        if key is None:
            n_drop = len(drop)
            pct_drop = 100 * n_drop / len(all_s)
            print(f'  {label_r:>28}  {"—":>12}  {f"{n_drop} ({pct_drop:.0f}%)":>12}  {"":>10}')
        elif key == 'frag':
            a = r_all.get('frag', '-')
            b = r_filt.get('frag', '-')
            print(f'  {label_r:>28}  {a:>12}  {b:>12}  {"":>10}')
        else:
            a = r_all.get(key, 0)
            b = r_filt.get(key, 0)
            d = b - a
            fa = f'{a:{fmt}}{suffix}'
            fb = f'{b:{fmt}}{suffix}'
            fd = f'{d:+.1f}{suffix}' if suffix else f'{d:+.3f}'
            print(f'  {label_r:>28}  {fa:>12}  {fb:>12}  {fd:>10}')

    # dropped trades analysis
    print()
    print(f'  Dropped trades (vol >= {thresh}x):')
    print(f'  {"N":>28}  {len(drop):>12}  {"":>12}')
    print(f'  {"Expectancy":>28}  {drop["outcome_r"].mean():>+12.3f}  {"":>12}')
    print(f'  {"Win rate":>28}  {100*(drop["outcome_r"]>0).mean():>11.1f}%  {"":>12}')

    # year-by-year
    print()
    print(f'  Year-by-year expectancy:')
    print(f'  {"Year":>6}  {"No filter":>10}  {"Filtered":>10}  {"Delta":>8}  {"N_all":>6}  {"N_filt":>7}')
    for yr in sorted(all_s['date'].apply(lambda d: d.year).unique()):
        sa = all_s[all_s['date'].apply(lambda d: d.year) == yr]
        sf2 = filt[filt['date'].apply(lambda d: d.year) == yr]
        ea = sa['outcome_r'].mean()
        ef = sf2['outcome_r'].mean() if len(sf2) > 0 else float('nan')
        print(f'  {yr:>6}  {ea:>+10.3f}  {ef:>+10.3f}  {ef-ea:>+8.3f}  {len(sa):>6}  {len(sf2):>7}')
    ea_all = all_s['outcome_r'].mean()
    ef_all = filt['outcome_r'].mean()
    print(f'  {"ALL":>6}  {ea_all:>+10.3f}  {ef_all:>+10.3f}  {ef_all-ea_all:>+8.3f}  {len(all_s):>6}  {len(filt):>7}')
