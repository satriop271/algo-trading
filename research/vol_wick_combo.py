import sys, io, contextlib, re, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))
BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

# OR bar metrics (shift=1 vol rolling median — no look-ahead)
raw = df[df.index.hour == 14].copy()
raw['date'] = raw.index.date
or_bars = raw.groupby('date').first()
or_df = pd.DataFrame({
    'or_open': or_bars['open'], 'or_high': or_bars['high'],
    'or_low':  or_bars['low'],  'or_close': or_bars['close'],
    'or_vol':  or_bars['volume'],
})
or_df.index = pd.to_datetime(or_df.index)
or_df['or_range']    = or_df['or_high'] - or_df['or_low']
bull = or_df['or_close'] > or_df['or_open']
or_df['adverse_pct'] = np.where(
    bull,
    (or_df['or_high'] - or_df['or_close']) / or_df['or_range'],
    (or_df['or_close'] - or_df['or_low'])  / or_df['or_range'])
or_df['body_ratio']  = (or_df['or_close'] - or_df['or_open']).abs() / or_df['or_range']
or_df['vol_20d_med'] = or_df['or_vol'].rolling(20).median().shift(1)
or_df['vol_ratio']   = or_df['or_vol'] / or_df['vol_20d_med']

def attach(s):
    s = s.copy()
    s['date_ts'] = pd.to_datetime(s['date'])
    return s.merge(or_df[['adverse_pct', 'vol_ratio', 'body_ratio']],
                   left_on='date_ts', right_index=True, how='left')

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
        if 'WARNING' in line: r['frag'] = 'YES'
        if 'Concentration check passed' in line: r['frag'] = 'no'
    return r

def run(label, sf, base_cfg):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        analyze(sf, df, sc, label=label, cfg=base_cfg)
    return parse(buf.getvalue())

def prow(label, r, w=60):
    print(f'  {label:>{w}}  {r.get("cagr", 0):>6.1f}%  {r.get("sharpe", 0):>5.3f}  '
          f'{r.get("mdd", 0):>6.1f}%  {r.get("oos_cagr", 0):>6.1f}%  {r.get("oos_sharpe", 0):>5.3f}  '
          f'{r.get("oos_mdd", 0):>6.1f}%  {r.get("wr", 0):>5.1f}%  {r.get("expect", 0):>+6.3f}  '
          f'{r.get("n", 0):>5}  {r.get("rand", 0):>5.1f}%  {r.get("frag", "-"):>4}')

HDR = (f'  {"Variant":>60}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  '
       f'{"OOS%":>6}  {"OShrp":>5}  {"OSMDD":>6}  {"Win%":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>5}  {"Frag":>4}')
SEP = '-' * 130

# ── Combination sweep ─────────────────────────────────────────────────────────
for base_name, base_cfg, vol_t in [('BODYSTEP', BODYSTEP, 1.5), ('CLOSEBREAK', CLOSEBREAK, 2.0)]:
    print()
    print('=' * 70)
    print(f'{base_name}  vol<{vol_t}x combined with wick / body filters')
    print('=' * 70)
    print(HDR); print(SEP)

    all_s = attach(build_setups(df, base_cfg))
    all_s['outcome_r'] = all_s['side'] * (all_s['exit_price'] - all_s['entry']) / all_s['stop_dist']
    vf = all_s['vol_ratio'] < vol_t

    combos = [
        (f'{base_name} [ref — no filter]',              all_s),
        (f'{base_name} vol<{vol_t}x only',              all_s[vf]),
        (f'{base_name} vol<{vol_t}x + wick<10%',        all_s[vf & (all_s['adverse_pct'] < 0.10)]),
        (f'{base_name} vol<{vol_t}x + wick<20%',        all_s[vf & (all_s['adverse_pct'] < 0.20)]),
        (f'{base_name} vol<{vol_t}x + wick<30%',        all_s[vf & (all_s['adverse_pct'] < 0.30)]),
        (f'{base_name} vol<{vol_t}x + wick<40%',        all_s[vf & (all_s['adverse_pct'] < 0.40)]),
        (f'{base_name} vol<{vol_t}x + body>=0.20',      all_s[vf & (all_s['body_ratio'] >= 0.20)]),
        (f'{base_name} vol<{vol_t}x + body>=0.30',      all_s[vf & (all_s['body_ratio'] >= 0.30)]),
        (f'{base_name} vol<{vol_t}x + wick<20% + body>=0.20',
         all_s[vf & (all_s['adverse_pct'] < 0.20) & (all_s['body_ratio'] >= 0.20)]),
        (f'{base_name} vol<{vol_t}x + wick<30% + body>=0.20',
         all_s[vf & (all_s['adverse_pct'] < 0.30) & (all_s['body_ratio'] >= 0.20)]),
    ]

    for label, sf in combos:
        if len(sf) < 20:
            print(f'  {label:>60}  [too few N={len(sf)}]')
            continue
        r = run(label, sf, base_cfg)
        prow(label, r)

# ── Permutation on best combos ────────────────────────────────────────────────
print()
print('=' * 70)
print('PERMUTATION TEST (1000 shuffles)')
print('=' * 70)
print(f'  {"Variant":>52}  {"RealExp":>8}  {"RandMean":>9}  {"Z":>6}  {"Beat%":>7}  {"N":>5}')
print('-' * 90)

rng = np.random.default_rng(42)

perm_cases = [
    ('BODYSTEP   vol<1.5x only',              BODYSTEP,   lambda s: s['vol_ratio'] < 1.5),
    ('BODYSTEP   vol<1.5x + wick<20%',        BODYSTEP,   lambda s: (s['vol_ratio'] < 1.5) & (s['adverse_pct'] < 0.20)),
    ('BODYSTEP   vol<1.5x + wick<30%',        BODYSTEP,   lambda s: (s['vol_ratio'] < 1.5) & (s['adverse_pct'] < 0.30)),
    ('BODYSTEP   vol<1.5x + body>=0.20',      BODYSTEP,   lambda s: (s['vol_ratio'] < 1.5) & (s['body_ratio'] >= 0.20)),
    ('CLOSEBREAK vol<2.0x only',              CLOSEBREAK, lambda s: s['vol_ratio'] < 2.0),
    ('CLOSEBREAK vol<2.0x + wick<20%',        CLOSEBREAK, lambda s: (s['vol_ratio'] < 2.0) & (s['adverse_pct'] < 0.20)),
    ('CLOSEBREAK vol<2.0x + body>=0.20',      CLOSEBREAK, lambda s: (s['vol_ratio'] < 2.0) & (s['body_ratio'] >= 0.20)),
    ('CLOSEBREAK vol<2.0x + wick<20%+body>=0.20', CLOSEBREAK,
     lambda s: (s['vol_ratio'] < 2.0) & (s['adverse_pct'] < 0.20) & (s['body_ratio'] >= 0.20)),
]

for label, base_cfg, mask_fn in perm_cases:
    all_s = attach(build_setups(df, base_cfg))
    all_s['outcome_r'] = all_s['side'] * (all_s['exit_price'] - all_s['entry']) / all_s['stop_dist']
    sf = all_s[mask_fn(all_s)]
    real_exp = sf['outcome_r'].mean()
    real_n   = len(sf)
    beats = 0
    perm_exps = []
    for _ in range(1000):
        idx = rng.choice(len(all_s), size=real_n, replace=False)
        pe  = all_s['outcome_r'].values[idx].mean()
        perm_exps.append(pe)
        if pe >= real_exp:
            beats += 1
    beat_pct = 100 * (1 - beats / 1000)
    z = (real_exp - np.mean(perm_exps)) / (np.std(perm_exps) + 1e-9)
    print(f'  {label:>52}  {real_exp:>8.4f}  {np.mean(perm_exps):>9.4f}  {z:>6.2f}  {beat_pct:>7.1f}%  {real_n:>5}')
