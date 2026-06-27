"""
Test all M30 strategies on H1 timeframe as data exploration.
Builds H1 equivalents from TRAIL_PEAK_H1 base (correct H1 session params)
and runs each through analyze() (walk-forward + random baseline + concentration).
"""
import sys, io, contextlib, re
import numpy as np
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_PEAK_H1

# H1 equivalents of every M30 strategy
TRAIL_STEP_H1 = dict(**TRAIL_PEAK_H1, trail_r_tight=0.25, trail_switch_r=1.5)
BODYSTEP_H1 = dict(**TRAIL_STEP_H1, min_or_body_ratio=0.20)
BODYSTEP_VOLFILT_H1 = dict(**BODYSTEP_H1, vol_filter_threshold=1.5, vol_filter_window=20)

CLOSE_BREAKOUT_H1 = dict(
    **TRAIL_PEAK_H1,
    close_breakout=True, breakout_window=1,
    close_break_or_stop=True, close_break_stop_fraction=0.35,
    trail_r_tight=0.25, trail_switch_r=1.0,
    min_or_body_ratio=0.20,
)
CLOSE_BREAKOUT_W2_H1 = {**CLOSE_BREAKOUT_H1, 'breakout_window': 2}
CLOSE_BREAKOUT_W3_H1 = {**CLOSE_BREAKOUT_H1, 'breakout_window': 3}
CLOSEBREAK_VOLFILT_H1 = dict(**CLOSE_BREAKOUT_H1, vol_filter_threshold=2.0, vol_filter_window=20)

CASES = [
    ('TRAILPEAK-H1',        TRAIL_PEAK_H1),
    ('STEPTRAIL-H1',        TRAIL_STEP_H1),
    ('BODYSTEP-H1',         BODYSTEP_H1),
    ('BODYSTEP-VOLFILT-H1', BODYSTEP_VOLFILT_H1),
    ('CLOSEBREAK-W1-H1',    CLOSE_BREAKOUT_H1),
    ('CLOSEBREAK-W2-H1',    CLOSE_BREAKOUT_W2_H1),
    ('CLOSEBREAK-W3-H1',    CLOSE_BREAKOUT_W3_H1),
    ('CLOSEBREAK-VOLFILT-H1', CLOSEBREAK_VOLFILT_H1),
]

df, sc = load_mt5_data(TRAIL_PEAK_H1['symbol'], TRAIL_PEAK_H1['timeframe'], TRAIL_PEAK_H1.get('start_date'))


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
    # per-year N
    s['year'] = s['date'].apply(lambda d: d.year)
    yrs = s.groupby('year').size()
    r['nyr'] = yrs.mean()
    results[name] = r

# Table
print()
print('  ALL STRATEGIES ON H1 (USTEC, 2024-2026)')
hdr = (f'  {"Strategy":<22}  {"N":>4}  {"N/yr":>5}  {"Win%":>6}  {"Exp":>8}  '
       f'{"CAGR%":>7}  {"Shrp":>6}  {"MaxDD%":>7}  {"OOS%":>7}  {"OShrp":>6}  {"Rand%":>6}  {"Frag":>4}')
print(hdr)
print('  ' + '-'*112)
for name, _ in CASES:
    r = results[name]
    print(f'  {name:<22}  {r.get("n",0):>4}  {r.get("nyr",0):>5.0f}  {r.get("wr",0):>5.1f}%  {r.get("exp",0):>+8.3f}R  '
          f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>6.2f}  {r.get("mdd",0):>6.1f}%  '
          f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.2f}  {r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')
