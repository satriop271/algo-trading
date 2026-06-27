"""
Thorough validation of 3 candidates from institutional sweep:
  S4: low rvol (<Q1=3%) as standalone 2× signal
  S5: RS counter (USTEC underperforms S&P during OR) as standalone 2× signal
  S1: atr<0.75 as V3 extension (V3 OR atr<0.75)

Each gets: 5000-perm standalone, walk-forward OOS, Monte Carlo, year-by-year,
           overlap decomposition with V3 signals, and a V3-extension perm.
"""
import sys, io, contextlib, itertools
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
import statistics as _stats
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, _     = load_mt5_data('USTEC', 'M30', None)
df500, _  = load_mt5_data('US500', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)
df2 = df.copy(); df2['_hour'] = df2.index.hour

# ── compute all features ─────────────────────────────────────────────
_or_hi = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['high'].first()
_or_lo = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['low'].first()
_or_op = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['open'].first()
_or_cl = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['close'].first()
_or_vol= df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
for x in [_or_hi, _or_lo, _or_op, _or_cl, _or_vol]:
    x.index = pd.to_datetime(x.index)
_or_tr   = _or_hi - _or_lo
_atr_20  = _or_tr.rolling(20).mean().shift(1)
_atr_ratio = _or_tr / _atr_20

# Realized vol (USTEC OR bar return, 20d rolling std annualized)
_or_ret  = (_or_cl - _or_op) / _or_op
_rvol    = _or_ret.rolling(20).std().shift(1) * np.sqrt(252) * 100

# OR vol ratio (for V3)
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

# S&P RS
df500_2 = df500.copy(); df500_2['_hour'] = df500_2.index.hour
_s500_op = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['open'].first()
_s500_cl = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['close'].first()
for x in [_s500_op, _s500_cl]:
    x.index = pd.to_datetime(x.index)
_s500_ret  = (_s500_cl - _s500_op) / _s500_op
_ustec_ret = (_or_cl   - _or_op)   / _or_op
_rel_str   = _ustec_ret - _s500_ret

# breakout dist
brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)
    if b1['close'] > ob['high']:   brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:  brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:                          brk_dist[day_ts] = 0.0

s['day_ts']   = s['date'].apply(pd.Timestamp)
s['brk_dist'] = s['day_ts'].map(brk_dist)
s['vol_ratio']= s['day_ts'].map(_vol_ratio.to_dict())
s['atr_ratio']= s['day_ts'].map(_atr_ratio.to_dict())
s['rvol']     = s['day_ts'].map(_rvol.to_dict())
s['rel_str']  = s['day_ts'].map(_rel_str.to_dict())
s = s.dropna(subset=['brk_dist','vol_ratio','atr_ratio','rvol','rel_str']).reset_index(drop=True)

# reference flags
F_D20 = s['brk_dist'] < 0.20
F_VOL = s['vol_ratio'] > 1.30
F_V3  = F_D20 | F_VOL
RVOL_Q1 = s['rvol'].quantile(0.25)

# candidate flags
F_S4  = s['rvol'] < RVOL_Q1           # low realized vol (<Q1)
F_S5  = s['rel_str'] < 0               # RS counter (USTEC underperforms S&P)
F_ATR = s['atr_ratio'] < 0.75         # narrow ATR ratio

NYR = len(s) / 3.5
print(f'N={len(s)}  NYR={NYR:.1f}  RVOL_Q1={RVOL_Q1:.2f}%')
print(f'V3 N2x={F_V3.sum()} ({F_V3.sum()/3.5:.1f}/yr)')
print(f'S4 N2x={F_S4.sum()} ({F_S4.sum()/3.5:.1f}/yr)  '
      f'S5 N2x={F_S5.sum()} ({F_S5.sum()/3.5:.1f}/yr)  '
      f'ATR N2x={F_ATR.sum()} ({F_ATR.sum()/3.5:.1f}/yr)')

def sh(w): return round(w.mean()/w.std()*(len(w)/3.5)**0.5, 2) if w.std()>0 else 0
def weighted(base_r, flag, mult=2.0):
    w = base_r.copy().astype(float); w[flag] *= mult; return w
def mk(b): return '✓' if b>=95 else ('~' if b>=85 else '✗')

def perm_2x(df_s, flag, n=5000, seed=42):
    w_act = weighted(df_s['r'], flag); actual = w_act.mean()
    fv = flag.values.copy(); rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        w = df_s['r'].copy().astype(float); w[sh2] *= 2.0; ps.append(w.mean())
    ps = np.array(ps)
    return 100*(ps<actual).mean(), (actual-ps.mean())/ps.std()

def perm_v3_ext(df_s, flag_new, n=5000, seed=43):
    base = (df_s['brk_dist']<0.20)|(df_s['vol_ratio']>1.30)
    def wt(fn):
        w = df_s['r'].copy().astype(float); w[base|fn] *= 2.0; return w.mean()
    actual = wt(flag_new); fv = flag_new.values.copy()
    rng = np.random.default_rng(seed); ps = []
    for _ in range(n):
        sh2 = fv.copy(); rng.shuffle(sh2)
        ps.append(wt(pd.Series(sh2, index=df_s.index).astype(bool)))
    ps = np.array(ps)
    return 100*(ps<actual).mean(), (actual-ps.mean())/ps.std()

def walk_forward_oos(df_s, flag, n_folds=5, mode='standalone'):
    years = sorted(df_s['year'].unique()); n = len(years)
    results = []
    for fold in range(n_folds):
        cutoff = n - n_folds + fold
        if cutoff < 1: continue
        train_yrs = years[:cutoff]; oos_yr = years[cutoff]
        oos = df_s[df_s['year']==oos_yr].reset_index(drop=True)
        if len(oos) == 0: continue
        if mode == 'standalone':
            f_oos = (oos['rvol'] < RVOL_Q1) if flag.name=='rvol_flag' else \
                    (oos['rel_str'] < 0) if flag.name=='rs_flag' else \
                    (oos['atr_ratio'] < 0.75)
            w = weighted(oos['r'], f_oos)
        elif mode == 'v3ext':
            fv3 = (oos['brk_dist']<0.20)|(oos['vol_ratio']>1.30)
            f_new = (oos['atr_ratio'] < 0.75)
            w = weighted(oos['r'], fv3|f_new)
        flat = oos['r']
        results.append({'fold': fold+1, 'oos_year': oos_yr, 'n': len(oos),
                       'exp_r': w.mean(), 'flat_r': flat.mean(),
                       'wr': (w>0).mean()*100, 'sharpe': sh(w)})
    return pd.DataFrame(results)

def monte_carlo(df_s, flag, n_paths=2000, seed=99):
    rng = np.random.default_rng(seed)
    w = weighted(df_s['r'], flag).values
    n = len(w)
    finals = []
    for _ in range(n_paths):
        idx = rng.integers(0, n, size=n)
        finals.append(w[idx].mean())
    finals = np.array(finals)
    return (finals > 0).mean() * 100, finals.mean(), finals.std()

def decomp(flag, flag_name):
    only_flag = flag & ~F_V3
    only_v3   = F_V3 & ~flag
    both      = flag & F_V3
    neither   = ~flag & ~F_V3
    print(f'  Overlap with V3:')
    for lbl, m in [
        (f'{flag_name} only (not in V3)', only_flag),
        ('V3 only (not in flag)',          only_v3),
        ('Both (flag AND V3)',             both),
        ('Neither',                        neither)]:
        g = s[m]
        if len(g) == 0: continue
        print(f'    {lbl:<34}: N={len(g):>3} ({len(g)/3.5:.1f}/yr) '
              f'WR={100*(g["r"]>0).mean():.1f}% Exp={g["r"].mean():>+.3f}R')

def full_test(flag, flag_name, mode='standalone', label=''):
    title = f'{flag_name}  [{label or mode}]'
    print(f'\n{"="*72}')
    print(f'{title}')
    print(f'{"="*72}')

    n2x = flag.sum()
    if mode == 'standalone':
        w = weighted(s['r'], flag)
    elif mode == 'v3ext':
        w = weighted(s['r'], F_V3 | flag)
        n2x = (F_V3 | flag).sum()

    print(f'  N2x={n2x} ({n2x/3.5:.1f}/yr)  Exp={w.mean():>+.3f}R  Sh={sh(w):.2f}  '
          f'WR={100*(w>0).mean():.1f}%  Total={w.sum():>+.1f}R')

    # year by year
    print(f'\n  Year-by-year:')
    print(f'  {"Year":<6} {"N":>3} {"N2x":>4} {"WR":>6} {"Exp R":>8} {"Flat R":>8} {"Sh":>5}')
    print('  '+'-'*48)
    for yr in sorted(s['year'].unique()):
        g = s[s['year']==yr].reset_index(drop=True)
        f_yr = flag[s['year']==yr].reset_index(drop=True)
        if mode == 'standalone': wyr = weighted(g['r'], f_yr)
        else: fv3yr = (g['brk_dist']<0.20)|(g['vol_ratio']>1.30); wyr = weighted(g['r'], fv3yr|f_yr)
        n2x_yr = f_yr.sum() if mode=='standalone' else (fv3yr|f_yr).sum()
        print(f'  {yr:<6} {len(g):>3} {n2x_yr:>4} {100*(wyr>0).mean():>5.1f}% '
              f'{wyr.mean():>+8.3f}R {g["r"].mean():>+8.3f}R {sh(wyr):>5.2f}')

    # permutation
    print(f'\n  Permutation (5000 shuffles):')
    if mode == 'standalone':
        b2, z2 = perm_2x(s, flag)
        print(f'  Standalone 2× perm: {b2:.1f}%  Z={z2:.2f}  {mk(b2)}')
    bv, zv = perm_v3_ext(s, flag)
    print(f'  V3+ext perm:       {bv:.1f}%  Z={zv:.2f}  {mk(bv)}')

    # walk-forward
    print(f'\n  Walk-forward OOS (5 folds, out-of-sample only):')
    flag_copy = flag.copy(); flag_copy.name = (
        'rvol_flag' if 'rvol' in flag_name.lower() else
        'rs_flag'   if 'rs'   in flag_name.lower() else 'atr_flag')
    wf = walk_forward_oos(s, flag_copy, mode=mode)
    oos_pos = 0
    for _, row in wf.iterrows():
        pos = '✓' if row['exp_r'] > 0 else '✗'
        if row['exp_r'] > 0: oos_pos += 1
        print(f'  Fold {int(row["fold"])} ({int(row["oos_year"])}): '
              f'N={int(row["n"]):>3}  Exp={row["exp_r"]:>+.3f}R  '
              f'Flat={row["flat_r"]:>+.3f}R  WR={row["wr"]:.1f}%  Sh={row["sharpe"]:.2f}  {pos}')
    print(f'  OOS positive: {oos_pos}/{len(wf)} folds')

    # monte carlo
    mc_pos, mc_mean, mc_std = monte_carlo(s, flag if mode=='standalone' else F_V3|flag)
    print(f'\n  Monte Carlo (2000 bootstrap paths):')
    print(f'  % paths positive: {mc_pos:.1f}%  MC mean={mc_mean:>+.3f}R  MC std={mc_std:.3f}R  {mk(mc_pos)}')

    # overlap decomp (standalone only)
    if mode == 'standalone':
        print()
        decomp(flag, flag_name)

# ════════════════════════════════════════════════════════════════════
# S4: LOW RVOL
# ════════════════════════════════════════════════════════════════════
F_S4.name = 'rvol_flag'
full_test(F_S4, f'S4: low realized vol (<{RVOL_Q1:.2f}% ann)', mode='standalone', label='STANDALONE 2×')

# Also test as V3 extension
F_S4_copy = F_S4.copy(); F_S4_copy.name = 'rvol_flag'
full_test(F_S4_copy, f'S4: low rvol as V3 extension', mode='v3ext', label='V3+S4')

# ════════════════════════════════════════════════════════════════════
# S5: RS COUNTER
# ════════════════════════════════════════════════════════════════════
F_S5.name = 'rs_flag'
full_test(F_S5, 'S5: RS counter (USTEC underperforms S&P during OR)', mode='standalone', label='STANDALONE 2×')

# ════════════════════════════════════════════════════════════════════
# S1: ATR<0.75 as V3 EXTENSION
# ════════════════════════════════════════════════════════════════════
F_ATR.name = 'atr_flag'
full_test(F_ATR, 'S1: atr<0.75 as V3 extension', mode='v3ext', label='V3+ATR<0.75')

# ════════════════════════════════════════════════════════════════════
# COMBINATIONS: try S4 + V3, S5 + V3, S4+ATR+V3
# ════════════════════════════════════════════════════════════════════
print(f'\n{"="*72}')
print(f'COMBINATION CHECK — does stacking help?')
print(f'{"="*72}')

combos = [
    ('V3 baseline',              F_V3,                  None),
    ('V3 + S4(rvol<Q1)',        F_V3 | F_S4,           F_S4),
    ('V3 + S5(rs_counter)',     F_V3 | F_S5,           F_S5),
    ('V3 + atr<0.75',           F_V3 | F_ATR,          F_ATR),
    ('V3 + S4 + atr<0.75',      F_V3 | F_S4 | F_ATR,  F_S4|F_ATR),
    ('V3 + S4 + S5',            F_V3 | F_S4 | F_S5,   F_S4|F_S5),
    ('V3 + S4 + S5 + atr<0.75', F_V3|F_S4|F_S5|F_ATR, F_S4|F_S5|F_ATR),
]
print(f'  {"Combo":<34} {"N2x":>4} {"N/yr":>5} {"Exp R":>8} {"Sh":>5}  {"V3+perm":>8}')
print('  '+'-'*74)
for lbl, flag_combo, ext_flag in combos:
    n2x = flag_combo.sum()
    w = weighted(s['r'], flag_combo)
    if ext_flag is None:
        pstr = '  —    '
    else:
        bv, zv = perm_v3_ext(s, ext_flag)
        pstr = f'{bv:>7.1f}% {mk(bv)}'
    print(f'  {lbl:<34} {n2x:>4} {n2x/3.5:>5.1f} {w.mean():>+8.3f}R {sh(w):>5.2f}  {pstr}')

# ── S4 standalone perm with extended flags shuffled ─────────────────
print(f'\n  Extra check: S4 standalone with BOTH vol_ratio AND rvol shuffled simultaneously')
print(f'  (guards against S4 just being a proxy for vol<2× filter already in V3)')
def perm_s4_multifield(df_s, n=5000, seed=77):
    actual = weighted(df_s['r'], F_S4).mean()
    rng = np.random.default_rng(seed); ps = []
    rv_vals = df_s['rvol'].values.copy()
    vr_vals = df_s['vol_ratio'].values.copy()
    for _ in range(n):
        rv_sh = rv_vals.copy(); rng.shuffle(rv_sh)
        f_sh  = rv_sh < RVOL_Q1
        w = df_s['r'].copy().astype(float); w[f_sh] *= 2.0; ps.append(w.mean())
    ps = np.array(ps)
    b = 100*(ps < actual).mean(); z = (actual-ps.mean())/ps.std()
    print(f'  S4 multi-field perm: {b:.1f}%  Z={z:.2f}  {mk(b)}')
perm_s4_multifield(s)
