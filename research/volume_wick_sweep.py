"""
Explore OR bar volume and wick filters.

Volume ideas:
  - Skip low-volume OR bars (below rolling median/percentile)
  - Skip high-volume OR bars (abnormal spike = news/noise)
  - Volume ratio: OR bar vol / avg session vol

Wick ideas (existing filter is adverse-wick / range > thresh):
  - Total wick / range (both wicks combined — "doji-like" OR)
  - Favour wick on OPPOSITE side (confirms direction)
  - Wick on SAME side as trade direction (adverse wick) — existing filter
  - Combine body filter (min_or_body_ratio) with wick filter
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

def run_cfg(label, cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, cfg)
        analyze(s, df, sc, label=label, cfg=cfg)
    return parse(buf.getvalue())

def run_setups(label, sf, base_cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze(sf, df, sc, label=label, cfg=base_cfg)
    return parse(buf.getvalue())

def print_row(label, r, width=56):
    print(f'  {label:>{width}}  '
          f'{r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  {r.get("mdd",0):>6.1f}%  '
          f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>5.3f}  '
          f'{r.get("wr",0):>5.1f}%  {r.get("expect",0):>+6.3f}  '
          f'{r.get("n",0):>5}  {r.get("rand",0):>5.1f}%  {r.get("frag","-"):>4}')

HDR = f'  {"Variant":>56}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>6}  {"OShrp":>5}  {"Win%":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>5}  {"Frag":>4}'
SEP = '-' * 122

# ── PART 1: OR bar wick analysis ──────────────────────────────────────────────
print('=' * 70)
print('PART 1: OR BAR WICK ANALYSIS — distribution')
print('=' * 70)

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    s = build_setups(df, base_cfg)
    s['outcome_r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']

    # build OR bar metrics from raw df
    raw = df[df.index.hour == 14].copy()
    raw['date'] = raw.index.date
    or_bars = raw.groupby('date').first()
    or_df = pd.DataFrame({
        'or_open':  or_bars['open'],
        'or_high':  or_bars['high'],
        'or_low':   or_bars['low'],
        'or_close': or_bars['close'],
        'or_vol':   or_bars['volume'],
    })
    or_df['upper_wick']    = or_df['or_high'] - or_df[['or_open','or_close']].max(axis=1)
    or_df['lower_wick']    = or_df[['or_open','or_close']].min(axis=1) - or_df['or_low']
    or_df['or_range']      = or_df['or_high'] - or_df['or_low']
    or_df['body']          = (or_df['or_close'] - or_df['or_open']).abs()
    or_df['body_ratio']    = or_df['body'] / or_df['or_range']
    or_df['upper_pct']     = or_df['upper_wick'] / or_df['or_range']
    or_df['lower_pct']     = or_df['lower_wick'] / or_df['or_range']
    or_df['total_wick_pct']= (or_df['upper_wick'] + or_df['lower_wick']) / or_df['or_range']
    or_df['bull']          = or_df['or_close'] > or_df['or_open']
    # adverse wick: upper for bull, lower for bear
    or_df['adverse_wick_pct'] = np.where(or_df['bull'],
                                          or_df['upper_pct'], or_df['lower_pct'])
    or_df['favourable_wick_pct'] = np.where(or_df['bull'],
                                              or_df['lower_pct'], or_df['upper_pct'])

    # merge with setups
    s['date_ts'] = pd.to_datetime(s['date'])
    or_df.index = pd.to_datetime(or_df.index)
    s2 = s.merge(or_df[['adverse_wick_pct','favourable_wick_pct','total_wick_pct','body_ratio','or_vol']],
                 left_on='date_ts', right_index=True, how='left')

    print(f'\n  {base_name}  n={len(s2)}')
    print(f'  Adverse wick/range:    p25={s2["adverse_wick_pct"].quantile(.25):.2f}  p50={s2["adverse_wick_pct"].quantile(.50):.2f}  p75={s2["adverse_wick_pct"].quantile(.75):.2f}  p90={s2["adverse_wick_pct"].quantile(.90):.2f}')
    print(f'  Favourable wick/range: p25={s2["favourable_wick_pct"].quantile(.25):.2f}  p50={s2["favourable_wick_pct"].quantile(.50):.2f}  p75={s2["favourable_wick_pct"].quantile(.75):.2f}  p90={s2["favourable_wick_pct"].quantile(.90):.2f}')
    print(f'  Total wick/range:      p25={s2["total_wick_pct"].quantile(.25):.2f}  p50={s2["total_wick_pct"].quantile(.50):.2f}  p75={s2["total_wick_pct"].quantile(.75):.2f}  p90={s2["total_wick_pct"].quantile(.90):.2f}')
    print(f'  OR volume:             p25={s2["or_vol"].quantile(.25):.0f}  p50={s2["or_vol"].quantile(.50):.0f}  p75={s2["or_vol"].quantile(.75):.0f}  p90={s2["or_vol"].quantile(.90):.0f}')

    # expectancy by adverse-wick bucket
    print(f'\n  Expectancy by adverse_wick/range bucket:')
    bins   = [0, 0.10, 0.20, 0.30, 0.40, 0.50, 1.0]
    labels = ['<10%','10-20%','20-30%','30-40%','40-50%','>50%']
    s2['aw_bucket'] = pd.cut(s2['adverse_wick_pct'], bins=bins, labels=labels)
    g = s2.groupby('aw_bucket', observed=True)['outcome_r'].agg(['mean','count'])
    print(f'  {"Bucket":>10}  {"N":>5}  {"Expect":>8}  {"Win%":>7}')
    for bkt, row in g.iterrows():
        if row['count'] < 3: continue
        wr2 = 100*(s2[s2['aw_bucket']==bkt]['outcome_r'] > 0).mean()
        print(f'  {str(bkt):>10}  {row["count"]:>5.0f}  {row["mean"]:>+8.3f}  {wr2:>6.1f}%')

    # expectancy by volume bucket (rolling 20-day median ratio)
    or_df['vol_20d_med'] = or_df['or_vol'].rolling(20).median().shift(1)
    or_df['vol_ratio']   = or_df['or_vol'] / or_df['vol_20d_med']
    s2 = s2.merge(or_df[['vol_ratio']], left_on='date_ts', right_index=True, how='left')
    print(f'\n  Expectancy by OR volume ratio (vol / 20d median):')
    vbins   = [0, 0.5, 0.75, 1.0, 1.5, 2.0, 99]
    vlabels = ['<0.5x','0.5-0.75x','0.75-1.0x','1.0-1.5x','1.5-2.0x','>2.0x']
    s2['vbucket'] = pd.cut(s2['vol_ratio'], bins=vbins, labels=vlabels)
    g2 = s2.groupby('vbucket', observed=True)['outcome_r'].agg(['mean','count'])
    print(f'  {"Bucket":>12}  {"N":>5}  {"Expect":>8}  {"Win%":>7}')
    for bkt, row in g2.iterrows():
        if row['count'] < 3: continue
        wr2 = 100*(s2[s2['vbucket']==bkt]['outcome_r'] > 0).mean()
        print(f'  {str(bkt):>12}  {row["count"]:>5.0f}  {row["mean"]:>+8.3f}  {wr2:>6.1f}%')

# ── PART 2: wick filter sweep ─────────────────────────────────────────────────
print()
print('=' * 70)
print('PART 2: WICK FILTER SWEEP (existing wick_filter_threshold cfg key)')
print('  Skips setup if adverse_wick / range > threshold')
print('=' * 70)
print(HDR); print(SEP)

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    print(f'\n  -- {base_name} --')
    r = run_cfg(f'{base_name} [ref — no wick filter]', base_cfg)
    print_row(f'{base_name} [ref — no wick filter]', r)
    for thresh in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60]:
        cfg = {**base_cfg, 'wick_filter_threshold': thresh}
        r = run_cfg(f'{base_name} adverse_wick<{int(thresh*100)}% of range', cfg)
        print_row(f'{base_name} adverse_wick<{int(thresh*100)}% of range', r)

# ── PART 3: volume filter sweep ───────────────────────────────────────────────
print()
print('=' * 70)
print('PART 3: VOLUME FILTER SWEEP')
print('=' * 70)
print(HDR); print(SEP)

# Build volume ratio series (shift=1 so we use yesterday's rolling median)
raw = df[df.index.hour == 14].copy()
raw['date'] = raw.index.date
or_vols = raw.groupby('date')['volume'].first()
or_vols.index = pd.to_datetime(or_vols.index)
vol_20d_med = or_vols.rolling(20).median().shift(1)
vol_ratio   = or_vols / vol_20d_med  # >1 = above recent average

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    all_s = build_setups(df, base_cfg)
    all_s['date_ts'] = pd.to_datetime(all_s['date'])
    all_s['vol_ratio'] = all_s['date_ts'].map(vol_ratio)
    all_s['outcome_r'] = all_s['side'] * (all_s['exit_price'] - all_s['entry']) / all_s['stop_dist']

    print(f'\n  -- {base_name} --')
    r = run_setups(f'{base_name} [ref]', all_s, base_cfg)
    print_row(f'{base_name} [ref]', r)

    for label, mask in [
        (f'{base_name} vol_ratio > 0.5  (drop very low vol)',   all_s['vol_ratio'] > 0.5),
        (f'{base_name} vol_ratio > 0.75 (drop below-avg vol)',  all_s['vol_ratio'] > 0.75),
        (f'{base_name} vol_ratio < 1.5  (drop high vol spikes)',all_s['vol_ratio'] < 1.5),
        (f'{base_name} vol_ratio < 2.0  (drop extreme vol)',    all_s['vol_ratio'] < 2.0),
        (f'{base_name} vol_ratio 0.75-1.5 (normal vol band)',   (all_s['vol_ratio'] >= 0.75) & (all_s['vol_ratio'] < 1.5)),
        (f'{base_name} vol_ratio 0.5-2.0  (broad vol band)',    (all_s['vol_ratio'] >= 0.5)  & (all_s['vol_ratio'] < 2.0)),
        (f'{base_name} vol_ratio > 1.0  (above-avg vol only)',  all_s['vol_ratio'] > 1.0),
        (f'{base_name} vol_ratio > 1.5  (high vol only)',       all_s['vol_ratio'] > 1.5),
    ]:
        sf = all_s[mask]
        if len(sf) < 20:
            print(f'  {label:>56}  [too few]')
            continue
        r = run_setups(label, sf, base_cfg)
        print_row(label, r)
