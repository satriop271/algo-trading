"""All 10 live arms on full M30 history (no start_date filter)."""
import sys, io, contextlib, re
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import (
    TRAILING_M30, TRAIL_PEAK_M30, TRAIL_TIGHT_M30, TRAIL_STEP_M30,
    TRAIL_STEP_BODY_M30, BODYSTEP_VOLFILT_M30,
    CLOSE_BREAKOUT_M30, CLOSE_BREAKOUT_W2_M30, CLOSE_BREAKOUT_W3_M30,
    CLOSEBREAK_VOLFILT_M30,
)

def full(cfg):
    return {**cfg, 'start_date': None}

ARMS = [
    ('CTRL-M30',              full(TRAILING_M30)),
    ('TRAILPEAK-M30',         full(TRAIL_PEAK_M30)),
    ('TIGHTRAIL-M30',         full(TRAIL_TIGHT_M30)),
    ('STEPTRAIL-M30',         full(TRAIL_STEP_M30)),
    ('BODYSTEP-M30',          full(TRAIL_STEP_BODY_M30)),
    ('BODYSTEP-VOLFILT-M30',  full(BODYSTEP_VOLFILT_M30)),
    ('CLOSEBREAK-W1-M30',     full(CLOSE_BREAKOUT_M30)),
    ('CLOSEBREAK-W2-M30',     full(CLOSE_BREAKOUT_W2_M30)),
    ('CLOSEBREAK-W3-M30',     full(CLOSE_BREAKOUT_W3_M30)),
    ('CLOSEBREAK-VOLFILT-M30',full(CLOSEBREAK_VOLFILT_M30)),
]

def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr':float(m.group(1)),'sharpe':float(m.group(2)),'mdd':float(m.group(3)),'n':int(m.group(4))})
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
for name, cfg in ARMS:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=name, cfg=cfg)
    r = parse(buf.getvalue())
    s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    s['year'] = s['date'].apply(lambda d: d.year)
    r['wr']  = 100*(s['r']>0).mean() if len(s) else 0
    r['exp'] = s['r'].mean() if len(s) else 0
    r['nyr'] = s.groupby('year').size().mean() if len(s) else 0
    mcl = 0; cur = 0
    for v in s['r']:
        cur = cur+1 if v < 0 else 0
        mcl = max(mcl, cur)
    r['mcl'] = mcl
    results[name] = (r, s)

# --- summary table ---
NAMES = [n for n, _ in ARMS]
W = 22
SEP = '  ' + '-' * (20 + (W+2)*len(NAMES))

print()
print('ALL 10 ARMS — Full M30 history')
print(SEP)
print('  ' + 'Metric'.ljust(18) + ''.join(n.rjust(W+2) for n in NAMES))
print(SEP)

for hdr, col, fmt in [
    ('N total',     'n',          '.0f'),
    ('N/year avg',  'nyr',        '.1f'),
    ('CAGR%',       'cagr',       '.1f'),
    ('Sharpe',      'sharpe',     '.2f'),
    ('MaxDD%',      'mdd',        '.1f'),
    ('OOS CAGR%',   'oos_cagr',   '.1f'),
    ('OOS Sharpe',  'oos_sharpe', '.2f'),
    ('OOS MaxDD%',  'oos_mdd',    '.1f'),
    ('Win%',        'wr',         '.1f'),
    ('Expect R',    'exp',        '+.3f'),
    ('MCL',         'mcl',        '.0f'),
    ('Rand%',       'rand',       '.1f'),
    ('Conc',        'frag',       's'),
]:
    row = '  ' + hdr.ljust(18)
    for name in NAMES:
        v = results[name][0].get(col, '-')
        cell = str(v) if fmt == 's' or v == '-' else format(v, fmt)
        row += cell.rjust(W+2)
    print(row)

# --- year-by-year ---
print()
print('YEAR-BY-YEAR EXPECTANCY (Exp R / N)')
print(SEP)
print('  ' + 'Year'.ljust(6) + ''.join(n.rjust(W+2) for n in NAMES))
print(SEP)

all_years = sorted({y for _, (_, s) in zip(NAMES, results.values()) for y in s['year'].unique()})
for yr in all_years:
    row = '  ' + str(yr).ljust(6)
    for name in NAMES:
        s = results[name][1]
        sy = s[s['year'] == yr]
        cell = '{:+.3f}/{}'.format(sy['r'].mean(), len(sy)) if len(sy) else '-'
        row += cell.rjust(W+2)
    print(row)
