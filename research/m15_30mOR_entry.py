"""
30-min OR (or_bars=2 on M15) with entry/breakout detection on M15 granularity.
Key question: does finer M15 entry timing beat native M30?
Sweep CLOSEBREAK breakout_window in CLOCK TIME:
  M15 window: 1=15min, 2=30min, 3=45min, 4=60min after OR
  M30 ref:    1=30min, 2=60min
Also BODYSTEP (immediate entry) M15-30mOR vs M30.
"""
import sys, io, contextlib, re
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import (TRAIL_STEP_BODY_M30, BODYSTEP_VOLFILT_M30,
                         CLOSE_BREAKOUT_M30, CLOSEBREAK_VOLFILT_M30)

BASE_M15 = dict(
    symbol="USTEC", timeframe="M15", start_date="2024-01-01",
    min_session_bars=32, min_rest_of_day=20, lookout_bars=80,
    risk=0.01, max_lev=4, aum_0=25000,
    use_trailing_stop=True, breakeven_trigger_r=1.0,
    session_open_hour=14, end_of_session_hour=23,
    trail_peak=True, trail_r=1.0,
)
# 30-min OR on M15 = or_bars=2
def cb_m15(window, volf=False):
    c = dict(**BASE_M15, or_bars=2, close_breakout=True, breakout_window=window,
             close_break_or_stop=True, close_break_stop_fraction=0.35,
             trail_r_tight=0.25, trail_switch_r=1.0, min_or_body_ratio=0.20)
    if volf: c.update(vol_filter_threshold=2.0, vol_filter_window=20)
    return c
def body_m15(volf=False):
    c = dict(**BASE_M15, or_bars=2, trail_r_tight=0.25, trail_switch_r=1.5, min_or_body_ratio=0.20)
    if volf: c.update(vol_filter_threshold=1.5, vol_filter_window=20)
    return c

df15, sc15 = load_mt5_data('USTEC', 'M15', '2024-01-01')
df30, sc30 = load_mt5_data('USTEC', 'M30', '2024-01-01')


def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr':float(m.group(1)),'sharpe':float(m.group(2)),'mdd':float(m.group(3)),'n':int(m.group(4))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%', line)
            if m: r.update({'oos_cagr':float(m.group(1)),'oos_sharpe':float(m.group(2))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
        if 'WARNING' in line: r['frag'] = 'Y'
        if 'Concentration check passed' in line: r['frag'] = 'n'
    return r


def run(name, cfg, df, sc):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=name, cfg=cfg)
    r = parse(buf.getvalue())
    s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    r['wr']  = 100*(s['r']>0).mean() if len(s) else 0
    r['exp'] = s['r'].mean() if len(s) else 0
    return r


CASES = [
    # name, cfg, df, sc, clock-window-note
    ('CLOSEBREAK-VOLFILT M30 W1 (ref)', CLOSEBREAK_VOLFILT_M30, df30, sc30, '30min'),
    ('CLOSEBREAK-VOLFILT M15 w1',       cb_m15(1, True),  df15, sc15, '15min'),
    ('CLOSEBREAK-VOLFILT M15 w2',       cb_m15(2, True),  df15, sc15, '30min'),
    ('CLOSEBREAK-VOLFILT M15 w3',       cb_m15(3, True),  df15, sc15, '45min'),
    ('CLOSEBREAK-VOLFILT M15 w4',       cb_m15(4, True),  df15, sc15, '60min'),
    ('---', None, None, None, ''),
    ('CLOSEBREAK-W1 M30 (ref)',         CLOSE_BREAKOUT_M30, df30, sc30, '30min'),
    ('CLOSEBREAK M15 w2',               cb_m15(2, False), df15, sc15, '30min'),
    ('---', None, None, None, ''),
    ('BODYSTEP-VOLFILT M30 (ref)',      BODYSTEP_VOLFILT_M30, df30, sc30, 'immed'),
    ('BODYSTEP-VOLFILT M15-30mOR',      body_m15(True),   df15, sc15, 'immed'),
    ('BODYSTEP M30 (ref)',              TRAIL_STEP_BODY_M30, df30, sc30, 'immed'),
    ('BODYSTEP M15-30mOR',              body_m15(False),  df15, sc15, 'immed'),
]

print()
print('  30-min OR, entry on M15 granularity vs native M30')
hdr = (f'  {"Strategy":<36}  {"Clk":>5}  {"N":>4}  {"Win%":>6}  {"Exp":>8}  '
       f'{"CAGR%":>7}  {"Shrp":>6}  {"MaxDD%":>7}  {"OOS%":>7}  {"OShrp":>6}  {"Rand%":>6}  {"Frag":>4}')
print(hdr)
print('  ' + '-'*120)
for name, cfg, df, sc, clk in CASES:
    if name == '---':
        print('  ' + '-'*120)
        continue
    r = run(name, cfg, df, sc)
    print(f'  {name:<36}  {clk:>5}  {r.get("n",0):>4}  {r.get("wr",0):>5.1f}%  {r.get("exp",0):>+8.3f}R  '
          f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>6.2f}  {r.get("mdd",0):>6.1f}%  '
          f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.2f}  {r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')
