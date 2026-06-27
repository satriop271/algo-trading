import sys, io, contextlib, re
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
from orb.core import build_setups, load_mt5_data, analyze
from orb.configs import TRAIL_STEP_M30, CLOSE_BREAKOUT_M30

df, sc = load_mt5_data(TRAIL_STEP_M30['symbol'], TRAIL_STEP_M30['timeframe'], TRAIL_STEP_M30.get('start_date'))

BODYSTEP   = {**TRAIL_STEP_M30, 'min_or_body_ratio': 0.20}
CLOSEBREAK = CLOSE_BREAKOUT_M30

daily = df['close'].resample('D').last().dropna()


def make_trend(ma_type, period, shift=1):
    """Build date->trend dict. shift=1: use yesterday close vs MA (no look-ahead)."""
    if ma_type == 'ema':
        ma = daily.ewm(span=period, adjust=False).mean()
    else:
        ma = daily.rolling(period).mean()
    trend_raw = pd.Series(np.where(daily > ma, 1, -1), index=daily.index)
    trend_shifted = trend_raw.shift(shift)
    return {pd.Timestamp(d): v for d, v in trend_shifted.items() if not pd.isna(v)}


def apply_filter(setups, ts):
    s = setups.copy()
    s['trend'] = s['date'].apply(lambda d: ts.get(pd.Timestamp(d), np.nan))
    return s[s['trend'] == s['side']]


def parse_analyze(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m:
                r.update({'cagr': float(m.group(1)), 'sharpe': float(m.group(2)),
                          'mdd': float(m.group(3)), 'n': int(m.group(4))})
        if 'Win rate' in line:
            m = re.search(r'Win rate: ([\d.]+)%.*Expect: ([+-]?[\d.]+)', line)
            if m:
                r.update({'wr': float(m.group(1)), 'expect': float(m.group(2))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.]+)%.*Sharpe=([\d.]+).*MaxDD=(-[\d.]+)%', line)
            if m:
                r.update({'oos_cagr': float(m.group(1)), 'oos_sharpe': float(m.group(2)), 'oos_mdd': float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m:
                r['rand'] = float(m.group(1))
    return r


# ── Part 1: look-ahead corrected results ─────────────────────────────────────
print('=' * 80)
print('PART 1: LOOK-AHEAD CORRECTED (shift=1 day — use yesterday close vs MA)')
print('=' * 80)
hdr = f'  {"Variant":>46}  {"CAGR":>7}  {"Shrp":>5}  {"MDD":>7}  {"OOS%":>7}  {"OShrp":>6}  {"Win%":>6}  {"Exp":>6}  {"N":>5}  {"Rnd%":>6}'
print(hdr)
print('-' * 114)

variants = [
    ('BODYSTEP   [no filter]',       BODYSTEP,   None),
    ('CLOSEBREAK [no filter]',       CLOSEBREAK, None),
    ('BODYSTEP   EMA10 shift=0 [LA]', BODYSTEP,  make_trend('ema', 10, shift=0)),
    ('CLOSEBREAK EMA10 shift=0 [LA]', CLOSEBREAK, make_trend('ema', 10, shift=0)),
    ('BODYSTEP   EMA10 shift=1',     BODYSTEP,   make_trend('ema', 10, shift=1)),
    ('CLOSEBREAK EMA10 shift=1',     CLOSEBREAK, make_trend('ema', 10, shift=1)),
    ('BODYSTEP   SMA10 shift=1',     BODYSTEP,   make_trend('sma', 10, shift=1)),
    ('CLOSEBREAK SMA10 shift=1',     CLOSEBREAK, make_trend('sma', 10, shift=1)),
    ('BODYSTEP   EMA20 shift=1',     BODYSTEP,   make_trend('ema', 20, shift=1)),
    ('CLOSEBREAK EMA20 shift=1',     CLOSEBREAK, make_trend('ema', 20, shift=1)),
    ('BODYSTEP   EMA50 shift=1',     BODYSTEP,   make_trend('ema', 50, shift=1)),
    ('CLOSEBREAK EMA50 shift=1',     CLOSEBREAK, make_trend('ema', 50, shift=1)),
]

stored = {}
for label, base_cfg, ts in variants:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        s = build_setups(df, base_cfg)
        sf = apply_filter(s, ts) if ts is not None else s
        analyze(sf, df, sc, label=label, cfg=base_cfg)
    r = parse_analyze(buf.getvalue())
    stored[label] = (r, sf, ts, base_cfg)
    row = (f'{r.get("cagr", 0):.1f}%', f'{r.get("sharpe", 0):.3f}',
           f'{r.get("mdd", 0):.1f}%', f'{r.get("oos_cagr", 0):.1f}%',
           f'{r.get("oos_sharpe", 0):.3f}', f'{r.get("wr", 0):.1f}%',
           f'{r.get("expect", 0):+.3f}', str(r.get("n", 0)), f'{r.get("rand", 0):.1f}%')
    print(f'  {label:>46}  {row[0]:>7}  {row[1]:>5}  {row[2]:>7}  {row[3]:>7}  {row[4]:>6}  {row[5]:>6}  {row[6]:>6}  {row[7]:>5}  {row[8]:>6}')

# ── Part 2: year-by-year breakdown ────────────────────────────────────────────
print()
print('=' * 80)
print('PART 2: YEAR-BY-YEAR (EMA10 shift=1)')
print('=' * 80)
ts_ema10 = make_trend('ema', 10, shift=1)
for strategy, base_cfg in [('BODYSTEP', BODYSTEP), ('CLOSEBREAK', CLOSEBREAK)]:
    print(f'\n  {strategy}')
    s_all = build_setups(df, base_cfg)
    s_all['outcome_r'] = s_all['side'] * (s_all['exit_price'] - s_all['entry']) / s_all['stop_dist']
    s_filt = apply_filter(s_all, ts_ema10)
    s_filt['outcome_r'] = s_filt['side'] * (s_filt['exit_price'] - s_filt['entry']) / s_filt['stop_dist']
    print(f'  {"Year":>6}  {"N_base":>7}  {"N_filt":>7}  {"Exp_base":>9}  {"Exp_filt":>9}  {"Win_base":>9}  {"Win_filt":>9}')
    for yr in sorted(s_all['date'].apply(lambda d: d.year).unique()):
        sb = s_all[s_all['date'].apply(lambda d: d.year) == yr]
        sf2 = s_filt[s_filt['date'].apply(lambda d: d.year) == yr]
        if len(sb) < 5:
            continue
        exp_b = sb['outcome_r'].mean()
        exp_f = sf2['outcome_r'].mean() if len(sf2) > 0 else float('nan')
        wr_b = 100 * (sb['outcome_r'] > 0).mean()
        wr_f = 100 * (sf2['outcome_r'] > 0).mean() if len(sf2) > 0 else float('nan')
        print(f'  {yr:>6}  {len(sb):>7}  {len(sf2):>7}  {exp_b:>+9.3f}  {exp_f:>+9.3f}  {wr_b:>8.1f}%  {wr_f:>8.1f}%')
    print(f'  {"ALL":>6}  {len(s_all):>7}  {len(s_filt):>7}  {s_all["outcome_r"].mean():>+9.3f}  {s_filt["outcome_r"].mean():>+9.3f}  {100*(s_all["outcome_r"]>0).mean():>8.1f}%  {100*(s_filt["outcome_r"]>0).mean():>8.1f}%')

# ── Part 3: permutation test ──────────────────────────────────────────────────
print()
print('=' * 80)
print('PART 3: PERMUTATION TEST (500 shuffles — does filter beat random label assignment?)')
print('=' * 80)
print(f'  {"Variant":>44}  {"RealExp":>8}  {"RandMean":>9}  {"RandStd":>8}  {"Z":>6}  {"Beat%":>7}')
print('-' * 90)

perm_variants = [
    ('BODYSTEP   EMA10 shift=1', BODYSTEP,   make_trend('ema', 10, shift=1)),
    ('CLOSEBREAK EMA10 shift=1', CLOSEBREAK, make_trend('ema', 10, shift=1)),
    ('BODYSTEP   SMA10 shift=1', BODYSTEP,   make_trend('sma', 10, shift=1)),
    ('CLOSEBREAK SMA10 shift=1', CLOSEBREAK, make_trend('sma', 10, shift=1)),
    ('BODYSTEP   EMA20 shift=1', BODYSTEP,   make_trend('ema', 20, shift=1)),
    ('CLOSEBREAK EMA20 shift=1', CLOSEBREAK, make_trend('ema', 20, shift=1)),
]

rng = np.random.default_rng(42)
for label, base_cfg, ts in perm_variants:
    all_s = build_setups(df, base_cfg)
    all_s['outcome_r'] = all_s['side'] * (all_s['exit_price'] - all_s['entry']) / all_s['stop_dist']
    sf = apply_filter(all_s, ts)
    real_exp = (sf['side'] * (sf['exit_price'] - sf['entry']) / sf['stop_dist']).mean()

    ts_keys = list(ts.keys())
    ts_vals = np.array(list(ts.values()))
    beats = 0
    perm_exps = []
    for _ in range(500):
        sh = rng.permutation(ts_vals)
        perm_ts = dict(zip(ts_keys, sh))
        ps = apply_filter(all_s, perm_ts)
        if len(ps) < 10:
            continue
        pe = ps['outcome_r'].mean()
        perm_exps.append(pe)
        if pe >= real_exp:
            beats += 1
    beat_pct = 100 * (1 - beats / 500)
    z = (real_exp - np.mean(perm_exps)) / (np.std(perm_exps) + 1e-9)
    print(f'  {label:>44}  {real_exp:>8.4f}  {np.mean(perm_exps):>9.4f}  {np.std(perm_exps):>8.4f}  {z:>6.2f}  {beat_pct:>7.1f}%')
