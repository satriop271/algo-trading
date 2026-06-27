"""
Deep validation of OR bar volume filter.
Questions to answer:
  1. Is the threshold stable? (fine-grained sweep 1.0x - 3.0x)
  2. Does the rolling window matter? (10d, 14d, 20d, 30d median)
  3. Is it monotonic? (expectancy should decline as vol_ratio rises)
  4. Month-by-month consistency
  5. Bootstrap confidence interval on permutation Z
  6. Alternative reference: hour-of-day avg volume vs rolling median
"""
import sys, io, contextlib, re, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))
BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

# OR bar volume series
raw = df[df.index.hour == 14].copy()
raw['date'] = raw.index.date
or_bars = raw.groupby('date').first()
or_vol = pd.Series(or_bars['volume'].values, index=pd.to_datetime(or_bars.index))

def make_vol_ratio(window):
    med = or_vol.rolling(window).median().shift(1)
    return or_vol / med

def attach(s, vol_ratio_series):
    s = s.copy()
    s['date_ts'] = pd.to_datetime(s['date'])
    s['vol_ratio'] = s['date_ts'].map(vol_ratio_series)
    s['outcome_r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    return s.dropna(subset=['vol_ratio'])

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
            if m: r.update({'oos_cagr': float(m.group(1)), 'oos_sharpe': float(m.group(2)),
                            'oos_mdd': float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
    return r

def run(label, sf, base_cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze(sf, df, sc, label=label, cfg=base_cfg)
    return parse(buf.getvalue())

rng = np.random.default_rng(42)

# ── Part 1: Monotonicity check — expectancy by vol_ratio bucket ───────────────
print('=' * 70)
print('PART 1: MONOTONICITY — does expectancy decline as vol_ratio rises?')
print('=' * 70)

vr20 = make_vol_ratio(20)
bins   = [0, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 99]
blabels= ['<0.5x','0.5-0.75','0.75-1.0','1.0-1.25','1.25-1.5','1.5-1.75','1.75-2.0','2.0-2.5','2.5-3.0','>3.0x']

for base_name, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    all_s = attach(build_setups(df, base_cfg), vr20)
    all_s['bucket'] = pd.cut(all_s['vol_ratio'], bins=bins, labels=blabels)
    g = all_s.groupby('bucket', observed=True)['outcome_r'].agg(['mean', 'count', 'std'])
    print(f'\n  {base_name}  (20d rolling median reference)')
    print(f'  {"Bucket":>12}  {"N":>5}  {"Expect":>8}  {"Win%":>7}  {"StdErr":>8}')
    for bkt, row in g.iterrows():
        if row['count'] < 5: continue
        wr2 = 100 * (all_s[all_s['bucket'] == bkt]['outcome_r'] > 0).mean()
        se  = row['std'] / (row['count'] ** 0.5) if row['count'] > 0 else 0
        print(f'  {str(bkt):>12}  {row["count"]:>5.0f}  {row["mean"]:>+8.3f}  {wr2:>6.1f}%  {se:>8.3f}')
    print(f'  {"ALL":>12}  {len(all_s):>5}  {all_s["outcome_r"].mean():>+8.3f}  '
          f'{100*(all_s["outcome_r"]>0).mean():>6.1f}%')

# ── Part 2: Fine-grained threshold sweep ─────────────────────────────────────
print()
print('=' * 70)
print('PART 2: FINE-GRAINED THRESHOLD SWEEP (20d window)')
print('=' * 70)
print(f'  {"Threshold":>12}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>7}  {"OShrp":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>6}')
print('-' * 80)

for base_name, base_cfg, ref_thresh in [('BODYSTEP', BODYSTEP, 1.5), ('CLOSEBREAK', CLOSEBREAK, 2.0)]:
    print(f'\n  {base_name}')
    all_s = attach(build_setups(df, base_cfg), vr20)
    for thresh in [1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 2.0, 2.5, 3.0]:
        sf = all_s[all_s['vol_ratio'] < thresh]
        if len(sf) < 20: continue
        r = run(f'{base_name} vol<{thresh}x', sf, base_cfg)
        marker = ' <--' if thresh == ref_thresh else ''
        print(f'  {f"vol_ratio < {thresh}x":>12}  {r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  '
              f'{r.get("mdd",0):>6.1f}%  {r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  '
              f'{r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  {r.get("rand",0):>6.1f}%{marker}')

# ── Part 3: Rolling window robustness ─────────────────────────────────────────
print()
print('=' * 70)
print('PART 3: ROLLING WINDOW ROBUSTNESS (does choice of window matter?)')
print('=' * 70)
print(f'  {"Variant":>44}  {"CAGR":>7}  {"Shrp":>5}  {"OOS%":>7}  {"OShrp":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>6}')
print('-' * 90)

for base_name, base_cfg, thresh in [('BODYSTEP', BODYSTEP, 1.5), ('CLOSEBREAK', CLOSEBREAK, 2.0)]:
    print(f'\n  {base_name}  (threshold={thresh}x)')
    # reference
    all_ref = attach(build_setups(df, base_cfg), vr20)
    r = run(f'{base_name} [ref no filter]', all_ref, base_cfg)
    print(f'  {"[ref — no filter]":>44}  {r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  '
          f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  '
          f'{r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  {r.get("rand",0):>6.1f}%')
    for window in [10, 14, 20, 30, 60]:
        vr = make_vol_ratio(window)
        all_s = attach(build_setups(df, base_cfg), vr)
        sf = all_s[all_s['vol_ratio'] < thresh]
        if len(sf) < 20: continue
        r = run(f'{base_name} {window}d window vol<{thresh}x', sf, base_cfg)
        marker = ' <-- current' if window == 20 else ''
        print(f'  {f"{window}d rolling median, vol<{thresh}x":>44}  {r.get("cagr",0):>6.1f}%  {r.get("sharpe",0):>5.3f}  '
              f'{r.get("oos_cagr",0):>6.1f}%  {r.get("oos_sharpe",0):>6.3f}  '
              f'{r.get("expect",0):>+6.3f}  {r.get("n",0):>5}  {r.get("rand",0):>6.1f}%{marker}')

# ── Part 4: Month-by-month consistency ───────────────────────────────────────
print()
print('=' * 70)
print('PART 4: MONTH-BY-MONTH CONSISTENCY')
print('=' * 70)

for base_name, base_cfg, thresh in [('BODYSTEP', BODYSTEP, 1.5), ('CLOSEBREAK', CLOSEBREAK, 2.0)]:
    all_s = attach(build_setups(df, base_cfg), vr20)
    filt  = all_s[all_s['vol_ratio'] < thresh]
    all_s['ym'] = all_s['date'].apply(lambda d: (d.year, d.month))
    filt  = filt.copy(); filt['ym'] = filt['date'].apply(lambda d: (d.year, d.month))

    months_all  = all_s.groupby('ym')['outcome_r'].agg(['mean', 'count'])
    months_filt = filt.groupby('ym')['outcome_r'].agg(['mean', 'count'])
    merged = months_all.join(months_filt, lsuffix='_all', rsuffix='_filt').dropna()

    better = (merged['mean_filt'] > merged['mean_all']).sum()
    total  = len(merged)
    print(f'\n  {base_name} vol<{thresh}x: filter improves expectancy in {better}/{total} months '
          f'({100*better/total:.0f}%)')

    # show quarterly
    all_s['quarter'] = all_s['date'].apply(lambda d: f'{d.year}Q{(d.month-1)//3+1}')
    filt2 = filt.copy(); filt2['quarter'] = filt2['date'].apply(lambda d: f'{d.year}Q{(d.month-1)//3+1}')
    print(f'  {"Quarter":>8}  {"N_all":>6}  {"N_filt":>7}  {"Exp_all":>9}  {"Exp_filt":>10}  {"Better?":>8}')
    for q in sorted(all_s['quarter'].unique()):
        sa = all_s[all_s['quarter'] == q]
        sf2 = filt2[filt2['quarter'] == q]
        if len(sa) < 5: continue
        ea = sa['outcome_r'].mean()
        ef = sf2['outcome_r'].mean() if len(sf2) > 0 else float('nan')
        better_flag = 'YES' if ef > ea else 'no'
        print(f'  {q:>8}  {len(sa):>6}  {len(sf2):>7}  {ea:>+9.3f}  {ef:>+10.3f}  {better_flag:>8}')

# ── Part 5: Deep permutation with bootstrap CI ────────────────────────────────
print()
print('=' * 70)
print('PART 5: DEEP PERMUTATION (2000 shuffles) + BOOTSTRAP CI')
print('=' * 70)
print(f'  {"Variant":>44}  {"Z":>6}  {"Beat%":>7}  {"p-value":>8}  {"N":>5}')
print('-' * 75)

for base_name, base_cfg, thresh in [('BODYSTEP', BODYSTEP, 1.5), ('CLOSEBREAK', CLOSEBREAK, 2.0)]:
    all_s = attach(build_setups(df, base_cfg), vr20)
    sf    = all_s[all_s['vol_ratio'] < thresh]
    real_exp = sf['outcome_r'].mean()
    real_n   = len(sf)

    beats = 0; perm_exps = []
    for _ in range(2000):
        idx = rng.choice(len(all_s), size=real_n, replace=False)
        pe  = all_s['outcome_r'].values[idx].mean()
        perm_exps.append(pe)
        if pe >= real_exp: beats += 1

    beat_pct = 100 * (1 - beats / 2000)
    p_val    = beats / 2000
    z = (real_exp - np.mean(perm_exps)) / (np.std(perm_exps) + 1e-9)
    label = f'{base_name} vol<{thresh}x'
    print(f'  {label:>44}  {z:>6.2f}  {beat_pct:>7.1f}%  {p_val:>8.4f}  {real_n:>5}')

    # bootstrap CI on the Z statistic itself
    boot_zs = []
    for _ in range(500):
        boot_idx = rng.choice(len(all_s), size=len(all_s), replace=True)
        boot_s   = all_s.iloc[boot_idx]
        boot_sf  = boot_s[boot_s['vol_ratio'] < thresh]
        if len(boot_sf) < 10: continue
        boot_exp = boot_sf['outcome_r'].mean()
        boot_all_exp = boot_s['outcome_r'].mean()
        boot_zs.append(boot_exp - boot_all_exp)

    print(f'  {"Bootstrap improvement (filt-all):":>44}  '
          f'mean={np.mean(boot_zs):>+.4f}  '
          f'p5={np.percentile(boot_zs, 5):>+.4f}  '
          f'p95={np.percentile(boot_zs, 95):>+.4f}')
    pct_positive = 100 * (np.array(boot_zs) > 0).mean()
    print(f'  {"Bootstrap: filter > base in":>44}  {pct_positive:.1f}% of resamples')
