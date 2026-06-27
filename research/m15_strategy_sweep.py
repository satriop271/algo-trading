"""
Test strategies on M15. Two OR-window variants:
  or_bars=1 -> 15-min opening range (entry 14:15)
  or_bars=2 -> 30-min opening range (same as M30) but 15-min entry/breakout/trail granularity
Compares against the known M30 numbers.
"""
import sys, io, contextlib, re
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAILING_M30

# M15 base — copy M30 session params, swap timeframe. min_session_bars doubles (15min bars).
BASE_M15 = dict(
    symbol="USTEC", timeframe="M15", start_date="2024-01-01",
    min_session_bars=32, min_rest_of_day=20, lookout_bars=80,
    risk=0.01, max_lev=4, aum_0=25000,
    use_trailing_stop=True, breakeven_trigger_r=1.0,
    session_open_hour=14, end_of_session_hour=23,
    trail_peak=True, trail_r=1.0,
)

def steptrail(orn):  return dict(**BASE_M15, or_bars=orn, trail_r_tight=0.25, trail_switch_r=1.5)
def bodystep(orn):   return dict(**BASE_M15, or_bars=orn, trail_r_tight=0.25, trail_switch_r=1.5, min_or_body_ratio=0.20)
def bodyvolf(orn):   return dict(**BASE_M15, or_bars=orn, trail_r_tight=0.25, trail_switch_r=1.5, min_or_body_ratio=0.20, vol_filter_threshold=1.5, vol_filter_window=20)
def closebreak(orn): return dict(**BASE_M15, or_bars=orn, close_breakout=True, breakout_window=1, close_break_or_stop=True, close_break_stop_fraction=0.35, trail_r_tight=0.25, trail_switch_r=1.0, min_or_body_ratio=0.20)
def cbvolf(orn):     return dict(**BASE_M15, or_bars=orn, close_breakout=True, breakout_window=1, close_break_or_stop=True, close_break_stop_fraction=0.35, trail_r_tight=0.25, trail_switch_r=1.0, min_or_body_ratio=0.20, vol_filter_threshold=2.0, vol_filter_window=20)

CASES = []
for orn, tag in [(1, '15mOR'), (2, '30mOR')]:
    CASES += [
        (f'STEPTRAIL-M15-{tag}',        steptrail(orn)),
        (f'BODYSTEP-M15-{tag}',         bodystep(orn)),
        (f'BODYSTEP-VOLFILT-M15-{tag}', bodyvolf(orn)),
        (f'CLOSEBREAK-W1-M15-{tag}',    closebreak(orn)),
        (f'CLOSEBREAK-VOLFILT-M15-{tag}', cbvolf(orn)),
    ]

df, sc = load_mt5_data(BASE_M15['symbol'], BASE_M15['timeframe'], BASE_M15.get('start_date'))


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


results = {}
for name, cfg in CASES:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=name, cfg=cfg)
    r = parse(buf.getvalue())
    s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    r['wr']  = 100*(s['r']>0).mean() if len(s) else 0
    r['exp'] = s['r'].mean() if len(s) else 0
    s['year'] = s['date'].apply(lambda d: d.year)
    r['nyr'] = s.groupby('year').size().mean() if len(s) else 0
    results[name] = r

print()
print('  STRATEGIES ON M15 (USTEC, 2024-2026)  [15mOR=15min range/14:15 entry, 30mOR=30min range/15min granularity]')
hdr = (f'  {"Strategy":<30}  {"N":>4}  {"N/yr":>5}  {"Win%":>6}  {"Exp":>8}  '
       f'{"CAGR%":>7}  {"Shrp":>6}  {"MaxDD%":>7}  {"OOS%":>7}  {"OShrp":>6}  {"Rand%":>6}  {"Frag":>4}')
print(hdr)
print('  ' + '-'*120)
for name, _ in CASES:
    r = results[name]
    print(f'  {name:<30}  {r.get("n",0):>4}  {r.get("nyr",0):>5.0f}  {r.get("wr",0):>5.1f}%  {r.get("exp",0):>+8.3f}R  '
          f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>6.2f}  {r.get("mdd",0):>6.1f}%  '
          f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.2f}  {r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')
