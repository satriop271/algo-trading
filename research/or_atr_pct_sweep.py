"""
OR range as % of daily ATR — sweep min/max filter thresholds.

Daily ATR = 14-day ATR computed from daily OHLC, shifted 1 day (no look-ahead).
OR range / daily_atr gives a normalised measure of how "big" today's OR is.

Hypothesis:
  - Small OR / ATR  → tight, compressed — may break out hard OR be noisy
  - Large OR / ATR  → OR already consumed daily range, breakout has less room
"""
import sys, io, contextlib, re
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))

BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

# ── Build daily ATR (14-day, shift=1 to avoid look-ahead) ───────────────────
daily_ohlc = df.resample('D').agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'}).dropna()

prev_close = daily_ohlc['close'].shift(1)
tr = pd.concat([
    daily_ohlc['high'] - daily_ohlc['low'],
    (daily_ohlc['high'] - prev_close).abs(),
    (daily_ohlc['low']  - prev_close).abs(),
], axis=1).max(axis=1)
daily_atr14 = tr.rolling(14).mean().shift(1)  # shift=1: yesterday's ATR at session open

# Map to date
atr_by_date = {pd.Timestamp(d): v for d, v in daily_atr14.items() if not pd.isna(v)}

# ── Attach OR pct to each setup ──────────────────────────────────────────────
def add_or_atr_pct(setups):
    s = setups.copy()
    s['daily_atr'] = s['date'].apply(lambda d: atr_by_date.get(pd.Timestamp(d), np.nan))
    s['or_atr_pct'] = s['or_range'] / s['daily_atr']
    return s

def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr': float(m.group(1)), 'sharpe': float(m.group(2)),
                            'mdd': float(m.group(3)), 'n': int(m.group(4))})
        if 'Win rate' in line:
            m = re.search(r'Win rate: ([\d.]+)%.*Expect: ([+-]?[\d.]+)', line)
            if m: r.update({'wr': float(m.group(1)), 'expect': float(m.group(2))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%', line)
            if m: r.update({'oos_cagr': float(m.group(1)), 'oos_sharpe': float(m.group(2)), 'oos_mdd': float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
    return r

def run(label, base_cfg, sf):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze(sf, df, sc, label=label, cfg=base_cfg)
    return parse(buf.getvalue())

def fmt(r):
    return (f'{r.get("cagr",0):.1f}%', f'{r.get("sharpe",0):.3f}',
            f'{r.get("mdd",0):.1f}%', f'{r.get("oos_cagr",0):.1f}%',
            f'{r.get("oos_sharpe",0):.3f}', f'{r.get("wr",0):.1f}%',
            f'{r.get("expect",0):+.3f}', str(r.get("n",0)), f'{r.get("rand",0):.1f}%')

# ── Part 1: distribution of OR/ATR across all setups ────────────────────────
print('PART 1: OR range / daily ATR distribution')
print('-' * 60)
for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    s = build_setups(df, base_cfg)
    s = add_or_atr_pct(s)
    s['outcome_r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    pcts = s['or_atr_pct'].dropna()
    print(f'\n  {base_name}  n={len(s)}  OR/ATR: '
          f'p10={pcts.quantile(0.10):.2f}  p25={pcts.quantile(0.25):.2f}  '
          f'p50={pcts.quantile(0.50):.2f}  p75={pcts.quantile(0.75):.2f}  '
          f'p90={pcts.quantile(0.90):.2f}')
    # expectancy by bucket
    bins = [0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.0, 99]
    labels_b = ['<0.10','0.10-0.15','0.15-0.20','0.20-0.25','0.25-0.30','0.30-0.40','0.40-0.50','0.50-0.70','0.70-1.0','>1.0']
    s['bucket'] = pd.cut(s['or_atr_pct'], bins=bins, labels=labels_b)
    g = s.groupby('bucket', observed=True)['outcome_r'].agg(['mean','count'])
    print(f'  {"Bucket":>12}  {"N":>5}  {"Expect":>8}  {"Win%":>7}')
    for bkt, row in g.iterrows():
        if row['count'] < 3: continue
        wr = 100 * (s[s['bucket']==bkt]['outcome_r'] > 0).mean()
        print(f'  {str(bkt):>12}  {row["count"]:>5.0f}  {row["mean"]:>+8.3f}  {wr:>6.1f}%')

# ── Part 2: filter sweep ─────────────────────────────────────────────────────
print()
print()
print('PART 2: FILTER SWEEP')
hdr = f'  {"Variant":>52}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>7}  {"OShrp":>6}  {"Win%":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>6}'
print(hdr)
print('-' * 117)

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    all_s = build_setups(df, base_cfg)
    all_s = add_or_atr_pct(all_s)

    sweep_rows = [
        (f'{base_name} [no filter ref]',         all_s),
        # keep only small OR (tight, compressed)
        (f'{base_name} OR/ATR < 0.20',           all_s[all_s['or_atr_pct'] < 0.20]),
        (f'{base_name} OR/ATR < 0.25',           all_s[all_s['or_atr_pct'] < 0.25]),
        (f'{base_name} OR/ATR < 0.30',           all_s[all_s['or_atr_pct'] < 0.30]),
        # keep only large OR
        (f'{base_name} OR/ATR > 0.25',           all_s[all_s['or_atr_pct'] > 0.25]),
        (f'{base_name} OR/ATR > 0.30',           all_s[all_s['or_atr_pct'] > 0.30]),
        (f'{base_name} OR/ATR > 0.40',           all_s[all_s['or_atr_pct'] > 0.40]),
        # band filters — exclude extremes
        (f'{base_name} OR/ATR 0.10-0.35',        all_s[(all_s['or_atr_pct'] >= 0.10) & (all_s['or_atr_pct'] <= 0.35)]),
        (f'{base_name} OR/ATR 0.15-0.40',        all_s[(all_s['or_atr_pct'] >= 0.15) & (all_s['or_atr_pct'] <= 0.40)]),
        (f'{base_name} OR/ATR 0.20-0.50',        all_s[(all_s['or_atr_pct'] >= 0.20) & (all_s['or_atr_pct'] <= 0.50)]),
    ]

    for label, sf in sweep_rows:
        if len(sf) < 20:
            print(f'  {label:>52}  [too few trades]')
            continue
        r = run(label, base_cfg, sf)
        row = fmt(r)
        print(f'  {label:>52}  {row[0]:>7}  {row[1]:>5}  {row[2]:>7}  {row[3]:>7}  {row[4]:>6}  {row[5]:>6}  {row[6]:>6}  {row[7]:>5}  {row[8]:>6}')
    print()

# ── Part 3: OR/ATR as regime — year-by-year for best filter ─────────────────
print()
print('PART 3: YEAR-BY-YEAR for best filter candidates')
for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    all_s = build_setups(df, base_cfg)
    all_s = add_or_atr_pct(all_s)
    all_s['outcome_r'] = all_s['side'] * (all_s['exit_price'] - all_s['entry']) / all_s['stop_dist']
    all_s['year'] = all_s['date'].apply(lambda d: d.year)

    print(f'\n  {base_name}  — OR/ATR < 0.25 vs no filter')
    filt = all_s[all_s['or_atr_pct'] < 0.25]
    print(f'  {"Year":>6}  {"N_all":>6}  {"Exp_all":>8}  {"N_filt":>7}  {"Exp_filt":>9}  {"Win_all":>8}  {"Win_filt":>9}')
    for yr in sorted(all_s['year'].unique()):
        sa = all_s[all_s['year'] == yr]
        sf2 = filt[filt['year'] == yr]
        if len(sa) < 5: continue
        exp_a = sa['outcome_r'].mean()
        exp_f = sf2['outcome_r'].mean() if len(sf2) > 0 else float('nan')
        wr_a  = 100 * (sa['outcome_r'] > 0).mean()
        wr_f  = 100 * (sf2['outcome_r'] > 0).mean() if len(sf2) > 0 else float('nan')
        print(f'  {yr:>6}  {len(sa):>6}  {exp_a:>+8.3f}  {len(sf2):>7}  {exp_f:>+9.3f}  {wr_a:>7.1f}%  {wr_f:>9.1f}%')
    print(f'  {"ALL":>6}  {len(all_s):>6}  {all_s["outcome_r"].mean():>+8.3f}  {len(filt):>7}  {filt["outcome_r"].mean():>+9.3f}  {100*(all_s["outcome_r"]>0).mean():>7.1f}%  {100*(filt["outcome_r"]>0).mean():>9.1f}%')
