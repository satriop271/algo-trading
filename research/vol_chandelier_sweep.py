"""
Sweep two ATR-based stop approaches:
  1. Vol-scaled initial stop  — stop = entry ± N * daily_ATR(14)  instead of OR edge
  2. Chandelier trail         — trail distance = M * bar_ATR(14)  instead of M * stop_dist
"""
import sys, io, contextlib, re
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))
BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

# ── Daily ATR(14), shift=1 (no look-ahead) ───────────────────────────────────
daily_ohlc = df.resample('D').agg({'open':'first','high':'max','low':'min','close':'last'}).dropna()
prev_close = daily_ohlc['close'].shift(1)
tr = pd.concat([daily_ohlc['high'] - daily_ohlc['low'],
                (daily_ohlc['high'] - prev_close).abs(),
                (daily_ohlc['low']  - prev_close).abs()], axis=1).max(axis=1)
daily_atr14 = tr.rolling(14).mean().shift(1)
atr_by_date = {pd.Timestamp(d): v for d, v in daily_atr14.items() if not pd.isna(v)}

print(f'  Daily ATR stats:  mean={daily_atr14.mean():.0f}  '
      f'p25={daily_atr14.quantile(0.25):.0f}  '
      f'p50={daily_atr14.quantile(0.50):.0f}  '
      f'p75={daily_atr14.quantile(0.75):.0f}')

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
    r = parse(buf.getvalue())
    return r

def row(r):
    return (f'{r.get("cagr",0):>6.1f}%', f'{r.get("sharpe",0):>5.3f}',
            f'{r.get("mdd",0):>6.1f}%', f'{r.get("oos_cagr",0):>6.1f}%',
            f'{r.get("oos_sharpe",0):>5.3f}', f'{r.get("oos_mdd",0):>6.1f}%',
            f'{r.get("wr",0):>5.1f}%', f'{r.get("expect",0):>+6.3f}',
            str(r.get("n",0)), f'{r.get("rand",0):>5.1f}%', r.get("frag","-"))

hdr = f'  {"Variant":>56}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>6}  {"OShrp":>5}  {"OSMDD":>6}  {"Win%":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>5}  {"Frag":>4}'
sep = '-' * 128

# ═══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 70)
print('PART 1 — VOL-SCALED INITIAL STOP  (stop = entry ± N × daily ATR14)')
print('=' * 70)
print(hdr); print(sep)

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    variants = [
        (f'{base_name} [ref — OR-edge stop]',     {**base_cfg}),
        (f'{base_name} vol-stop 0.25×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 0.25}),
        (f'{base_name} vol-stop 0.35×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 0.35}),
        (f'{base_name} vol-stop 0.50×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 0.50}),
        (f'{base_name} vol-stop 0.75×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 0.75}),
        (f'{base_name} vol-stop 1.00×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 1.00}),
        (f'{base_name} vol-stop 1.50×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 1.50}),
        (f'{base_name} vol-stop 2.00×ATR',        {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 2.00}),
    ]
    for label, cfg in variants:
        r = run(label, cfg)
        print(f'  {label:>56}  {"  ".join(row(r))}')
    print()

# ═══════════════════════════════════════════════════════════════════════════════
print()
print('=' * 70)
print('PART 2 — CHANDELIER TRAIL  (trail = M × bar ATR14, from running peak)')
print('  Note: trail_atr_mult replaces trail_r*stop_dist once BE triggered')
print('=' * 70)
print(hdr); print(sep)

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    variants = [
        (f'{base_name} [ref — 1.0R trail]',          {**base_cfg}),
        (f'{base_name} chandelier 0.50×ATR',          {**base_cfg, 'trail_atr_mult': 0.50}),
        (f'{base_name} chandelier 0.75×ATR',          {**base_cfg, 'trail_atr_mult': 0.75}),
        (f'{base_name} chandelier 1.00×ATR',          {**base_cfg, 'trail_atr_mult': 1.00}),
        (f'{base_name} chandelier 1.50×ATR',          {**base_cfg, 'trail_atr_mult': 1.50}),
        (f'{base_name} chandelier 2.00×ATR',          {**base_cfg, 'trail_atr_mult': 2.00}),
        (f'{base_name} chandelier 2.50×ATR',          {**base_cfg, 'trail_atr_mult': 2.50}),
        # combo: vol-stop entry + chandelier trail
        (f'{base_name} vol-stop 0.50×ATR + chan 1.0×ATR',
         {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 0.50, 'trail_atr_mult': 1.00}),
        (f'{base_name} vol-stop 0.50×ATR + chan 1.5×ATR',
         {**base_cfg, 'atr_series': atr_by_date, 'vol_stop_atr_mult': 0.50, 'trail_atr_mult': 1.50}),
    ]
    for label, cfg in variants:
        r = run(label, cfg)
        print(f'  {label:>56}  {"  ".join(row(r))}')
    print()
