"""Full M30 history backtest on all live strategies (2018-2026, ~8 years)."""
import sys, io, contextlib, re
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_BODY_M30, BODYSTEP_VOLFILT_M30, CLOSE_BREAKOUT_M30, CLOSEBREAK_VOLFILT_M30

CASES = [
    ('BODYSTEP',           {**TRAIL_STEP_BODY_M30,    'start_date': None}),
    ('BODYSTEP-VOLFILT',   {**BODYSTEP_VOLFILT_M30,   'start_date': None}),
    ('CLOSEBREAK-W1',      {**CLOSE_BREAKOUT_M30,     'start_date': None}),
    ('CLOSEBREAK-VOLFILT', {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}),
]

def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr':float(m.group(1)),'sharpe':float(m.group(2)),'mdd':float(m.group(3)),'n':int(m.group(4))})
        if 'Win rate' in line:
            m = re.search(r'Win rate: ([\d.]+)%.*Expect: ([+-]?[\d.]+).*Max consec losses: (\d+)', line)
            if m: r.update({'wr':float(m.group(1)),'expect':float(m.group(2)),'mcl':int(m.group(3))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%', line)
            if m: r.update({'oos_cagr':float(m.group(1)),'oos_sharpe':float(m.group(2)),'oos_mdd':float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
        if 'WARNING' in line: r['frag'] = 'fragile'
        if 'Concentration check passed' in line: r['frag'] = 'ok'
    return r

df, sc = load_mt5_data('USTEC', 'M30', None)

results = {}
for name, cfg in CASES:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=name, cfg=cfg)
    r = parse(buf.getvalue())
    s['outcome_r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    s['year'] = s['date'].apply(lambda d: d.year)
    r['nyr'] = s.groupby('year').size().mean()
    results[name] = (r, s)

W = 20
NAMES = [n for n, _ in CASES]
SEP = '  ' + '-' * (18 + (W + 2) * len(NAMES))

print()
print('Full M30 history (2018-2026, ~8 years)')
print(SEP)
header = '  ' + 'Metric'.ljust(16) + ''.join(n.rjust(W + 2) for n in NAMES)
print(header)
print(SEP)

for hdr, col, fmt in [
    ('N total',     'n',          '.0f'),
    ('N/year avg',  'nyr',        '.0f'),
    ('CAGR%',       'cagr',       '.1f'),
    ('Sharpe',      'sharpe',     '.2f'),
    ('MaxDD%',      'mdd',        '.1f'),
    ('OOS CAGR%',   'oos_cagr',   '.1f'),
    ('OOS Sharpe',  'oos_sharpe', '.2f'),
    ('OOS MaxDD%',  'oos_mdd',    '.1f'),
    ('Win%',        'wr',         '.1f'),
    ('Expect R',    'expect',     '+.3f'),
    ('MCL',         'mcl',        '.0f'),
    ('Rand%',       'rand',       '.1f'),
    ('Conc',        'frag',       's'),
]:
    row = '  ' + hdr.ljust(16)
    for name in NAMES:
        v = results[name][0].get(col, '-')
        cell = str(v) if fmt == 's' or v == '-' else format(v, fmt)
        row += cell.rjust(W + 2)
    print(row)

print()
print(SEP)
print('Year-by-year (Expect R / N trades)')
yr_header = '  ' + 'Year'.ljust(6) + ''.join(n.rjust(W + 2) for n in NAMES)
print(yr_header)
print(SEP)

all_years = sorted({y for _, (_, s) in zip(NAMES, results.values()) for y in s['year'].unique()})
for yr in all_years:
    row = '  ' + str(yr).ljust(6)
    for name in NAMES:
        s = results[name][1]
        sy = s[s['year'] == yr]
        if len(sy) == 0:
            cell = '-'
        else:
            cell = '{:+.3f}R/{}'.format(sy['outcome_r'].mean(), len(sy))
        row += cell.rjust(W + 2)
    print(row)
