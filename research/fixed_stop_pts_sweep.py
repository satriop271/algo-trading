"""
Sweep fixed-point stop placement vs existing OR-edge stop.
OR range: mean=86, p25=50, p50=72, p75=107
Stop dist (entry to OR edge): mean=69, p25=35, p50=58, p75=87
"""
import sys, io, contextlib, re
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))
BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr':float(m.group(1)),'sharpe':float(m.group(2)),'mdd':float(m.group(3)),'n':int(m.group(4))})
        if 'Win rate' in line:
            m = re.search(r'Win rate: ([\d.]+)%.*Expect: ([+-]?[\d.]+)', line)
            if m: r.update({'wr':float(m.group(1)),'expect':float(m.group(2))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%', line)
            if m: r.update({'oos_cagr':float(m.group(1)),'oos_sharpe':float(m.group(2)),'oos_mdd':float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
        if 'WARNING' in line: r['frag'] = 'YES'
        if 'Concentration check passed' in line: r['frag'] = 'no'
    return r

def run(label, cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=label, cfg=cfg)
    return parse(buf.getvalue())

hdr = f'  {"Variant":>52}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>7}  {"OShrp":>6}  {"OSMDD":>7}  {"Win%":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>6}  {"Frag":>4}'
sep = '-' * 130

POINTS = [20, 30, 40, 50, 60, 70, 80, 100, 120, 150]

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    print()
    print(f'{"="*70}')
    print(f'{base_name}')
    print(f'{"="*70}')
    print(hdr); print(sep)

    # reference
    r = run(f'{base_name} [ref — OR-edge stop]', base_cfg)
    print(f'  {base_name + " [ref — OR-edge stop]":>52}  '
          f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  {r.get("mdd",0):>6.1f}%  '
          f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  {r.get("oos_mdd",0):>6.1f}%  '
          f'{r.get("wr",0):>5.1f}%  {r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  '
          f'{r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')
    print()

    for pts in POINTS:
        cfg = {**base_cfg, 'fixed_stop_pts': pts}
        label = f'{base_name} fixed stop {pts}pts'
        r = run(label, cfg)
        print(f'  {label:>52}  '
              f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  {r.get("mdd",0):>6.1f}%  '
              f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  {r.get("oos_mdd",0):>6.1f}%  '
              f'{r.get("wr",0):>5.1f}%  {r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  '
              f'{r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')

    # also sweep min_stop_pts: only trade if OR-edge stop >= N pts (filter tight OR days)
    print()
    print(f'  --- min OR-edge stop filter (skip if stop_dist < N pts) ---')
    for min_pts in [20, 30, 40, 50, 60, 70, 80]:
        all_s = build_setups(df, base_cfg)
        sf = all_s[all_s['stop_dist'] >= min_pts]
        if len(sf) < 20:
            print(f'  {base_name + f" min_stop>={min_pts}pts":>52}  [too few]')
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            analyze(sf, df, sc, label=f'{base_name} min_stop>={min_pts}pts', cfg=base_cfg)
        r = parse(buf.getvalue())
        label = f'{base_name} only trade if OR-stop >= {min_pts}pts'
        print(f'  {label:>52}  '
              f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  {r.get("mdd",0):>6.1f}%  '
              f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  {r.get("oos_mdd",0):>6.1f}%  '
              f'{r.get("wr",0):>5.1f}%  {r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  '
              f'{r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')
