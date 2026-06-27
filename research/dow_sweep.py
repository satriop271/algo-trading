import sys, io, contextlib, re
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))
BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30
DAY_NAMES  = {0:'Mon', 1:'Tue', 2:'Wed', 3:'Thu', 4:'Fri'}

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
    return r

# ── Part 1: expectancy by day ─────────────────────────────────────────────────
print('PART 1: EXPECTANCY BY DAY OF WEEK')
print('-' * 70)
day_exp_store = {}
for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    s = build_setups(df, base_cfg)
    s['outcome_r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    s['dow'] = pd.to_datetime(s['date']).dt.dayofweek
    print(f'\n  {base_name}')
    print(f'  {"Day":>5}  {"N":>5}  {"Expect":>8}  {"WinPct":>8}  {"AvgWin":>8}  {"AvgLoss":>9}')
    day_exp = {}
    for d in range(5):
        sub = s[s['dow'] == d]
        if len(sub) < 5: continue
        exp = sub['outcome_r'].mean()
        day_exp[d] = exp
        wr  = 100 * (sub['outcome_r'] > 0).mean()
        aw  = sub[sub['outcome_r'] > 0]['outcome_r'].mean() if (sub['outcome_r'] > 0).any() else 0.0
        al  = sub[sub['outcome_r'] < 0]['outcome_r'].mean() if (sub['outcome_r'] < 0).any() else 0.0
        print(f'  {DAY_NAMES[d]:>5}  {len(sub):>5}  {exp:>+8.3f}  {wr:>7.1f}%  {aw:>+8.3f}  {al:>+9.3f}')
    print(f'  {"ALL":>5}  {len(s):>5}  {s["outcome_r"].mean():>+8.3f}  {100*(s["outcome_r"]>0).mean():>7.1f}%')
    day_exp_store[base_name] = day_exp

# ── Part 2: filter sweep ──────────────────────────────────────────────────────
print()
print('PART 2: FILTER SWEEP')
hdr = f'  {"Variant":>50}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>7}  {"OShrp":>6}  {"WinPct":>7}  {"Exp":>6}  {"N":>5}  {"Rnd%":>6}'
print(hdr)
print('-' * 114)

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    all_s = build_setups(df, base_cfg)
    all_s['dow'] = pd.to_datetime(all_s['date']).dt.dayofweek

    day_exp = day_exp_store[base_name]
    worst   = min(day_exp, key=day_exp.get)
    best2   = sorted(day_exp, key=day_exp.get, reverse=True)[:2]

    rows = [
        (f'{base_name} [ref all days]',                     all_s),
        (f'{base_name} drop Mon',                           all_s[all_s['dow'] != 0]),
        (f'{base_name} drop Tue',                           all_s[all_s['dow'] != 1]),
        (f'{base_name} drop Wed',                           all_s[all_s['dow'] != 2]),
        (f'{base_name} drop Thu',                           all_s[all_s['dow'] != 3]),
        (f'{base_name} drop Fri',                           all_s[all_s['dow'] != 4]),
        (f'{base_name} drop worst ({DAY_NAMES[worst]})',    all_s[all_s['dow'] != worst]),
        (f'{base_name} top-2 days only',                    all_s[all_s['dow'].isin(best2)]),
        (f'{base_name} Mon-Thu only',                       all_s[all_s['dow'] <= 3]),
        (f'{base_name} Tue-Thu only',                       all_s[(all_s['dow'] >= 1) & (all_s['dow'] <= 3)]),
    ]

    for label, sf in rows:
        if len(sf) < 20:
            print(f'  {label:>50}  [too few]')
            continue
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            analyze(sf, df, sc, label=label, cfg=base_cfg)
        r = parse(buf.getvalue())
        print(f'  {label:>50}  {r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  '
              f'{r.get("mdd",0):>6.1f}%  {r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  '
              f'{r.get("wr",0):>6.1f}%  {r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  {r.get("rand",0):>5.1f}%')
    print()
