"""
Sweep all 5 institutional signals — quick profiling, no deep validation yet.
Goal: identify which signals have real predictive value before committing to thorough tests.

1. ATR-normalized OR range     (already done individually — summarized here)
2. Pre-market gap / OR range   (overnight drift relative to OR size)
3. PDH/PDL proximity           (breaking institutional reference levels)
4. Realized vol regime         (USTEC 20d annualized vol as VIX proxy)
5. Relative strength vs S&P    (USTEC vs US500 during OR bar)

For each: bucket distribution, 2x sizing perm, V3 extension perm.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
import statistics as _stats
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc     = load_mt5_data('USTEC', 'M30', None)
df500, sc2 = load_mt5_data('US500', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

df2 = df.copy(); df2['_hour'] = df2.index.hour

# ── vol ratio (for V3 reference) ────────────────────────────────────
_or_vol = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
_or_vol.index = pd.to_datetime(_or_vol.index)
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

# ── OR bar ATR ratio ─────────────────────────────────────────────────
_or_hi = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['high'].first()
_or_lo = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['low'].first()
_or_op = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['open'].first()
_or_cl = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['close'].first()
for x in [_or_hi, _or_lo, _or_op, _or_cl]:
    x.index = pd.to_datetime(x.index)
_or_tr    = _or_hi - _or_lo
_atr_20   = _or_tr.rolling(20).mean().shift(1)
_atr_ratio= _or_tr / _atr_20

# ── pre-market gap ──────────────────────────────────────────────────
# Gap = today 14:00 open minus yesterday's last close (22:00 or 22:30 bar)
_session_close = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[(ddf['_hour'] >= 14) & (ddf['_hour'] < 23)].sort_index()
    if len(sess) == 0: continue
    _session_close[pd.Timestamp(day)] = float(sess.iloc[-1]['close'])

_gap_pts = {}
days_sorted = sorted(_session_close.keys())
for i, day in enumerate(days_sorted):
    if i == 0: continue
    prev = days_sorted[i-1]
    if (day - prev).days > 5: continue  # skip week gaps
    prev_close = _session_close[prev]
    today_open = _or_op.get(day)
    if today_open is None or pd.isna(today_open): continue
    _gap_pts[day] = float(today_open) - prev_close

# ── PDH / PDL ───────────────────────────────────────────────────────
_pdh = {}; _pdl = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[(ddf['_hour'] >= 14) & (ddf['_hour'] < 23)].sort_index()
    if len(sess) == 0: continue
    _pdh[pd.Timestamp(day)] = float(sess['high'].max())
    _pdl[pd.Timestamp(day)] = float(sess['low'].min())

_pdh_lag = {}; _pdl_lag = {}
days_sorted2 = sorted(_pdh.keys())
for i, day in enumerate(days_sorted2):
    if i == 0: continue
    prev = days_sorted2[i-1]
    if (day - prev).days > 5: continue
    _pdh_lag[day] = _pdh[prev]
    _pdl_lag[day] = _pdl[prev]

# ── realized vol (VIX proxy) ────────────────────────────────────────
# Daily return = OR bar return (close-open)/open
_or_ret = (_or_cl - _or_op) / _or_op
_rvol   = _or_ret.rolling(20).std().shift(1) * np.sqrt(252) * 100  # annualized %

# ── US500 relative strength ─────────────────────────────────────────
df500_2 = df500.copy(); df500_2['_hour'] = df500_2.index.hour
_s500_hi = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['high'].first()
_s500_lo = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['low'].first()
_s500_op = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['open'].first()
_s500_cl = df500_2[df500_2['_hour']==14].groupby(df500_2[df500_2['_hour']==14].index.date)['close'].first()
for x in [_s500_hi, _s500_lo, _s500_op, _s500_cl]:
    x.index = pd.to_datetime(x.index)
_s500_ret = (_s500_cl - _s500_op) / _s500_op
_ustec_ret= (_or_cl   - _or_op)   / _or_op
_rel_str  = _ustec_ret - _s500_ret   # positive = USTEC outperformed

# ── build master feature table ──────────────────────────────────────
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
s['atr_20']   = s['day_ts'].map(_atr_20.to_dict())
s['or_range_v']= s['day_ts'].map((_or_hi - _or_lo).to_dict())
s['gap_pts']  = s['day_ts'].map(_gap_pts)
s['pdh']      = s['day_ts'].map(_pdh_lag)
s['pdl']      = s['day_ts'].map(_pdl_lag)
s['or_hi']    = s['day_ts'].map(_or_hi.to_dict())
s['or_lo']    = s['day_ts'].map(_or_lo.to_dict())
s['or_op']    = s['day_ts'].map(_or_op.to_dict())
s['rvol']     = s['day_ts'].map(_rvol.to_dict())
s['rel_str']  = s['day_ts'].map(_rel_str.to_dict())
s['s500_ret'] = s['day_ts'].map(_s500_ret.to_dict())
s['ustec_ret']= s['day_ts'].map(_ustec_ret.to_dict())

# derived features
s['gap_pct_of_or'] = s['gap_pts'].abs() / s['or_range_v']
s['gap_dir_aligned'] = ((s['side']==1) & (s['gap_pts']>0)) | ((s['side']==-1) & (s['gap_pts']<0))
s['gap_dir_counter'] = ((s['side']==1) & (s['gap_pts']<0)) | ((s['side']==-1) & (s['gap_pts']>0))

# PDH/PDL: is trade breaking a prior day level?
s['breaks_pdh'] = (s['side']==1)  & (s['or_hi'] > s['pdh'])
s['breaks_pdl'] = (s['side']==-1) & (s['or_lo'] < s['pdl'])
s['breaks_pd']  = s['breaks_pdh'] | s['breaks_pdl']
s['within_pd']  = ~s['breaks_pd']
# how far past PDH/PDL did OR extend?
s['pd_extension'] = np.where(s['side']==1,
    (s['or_hi'] - s['pdh']) / s['or_range_v'],
    (s['pdl']  - s['or_lo']) / s['or_range_v'])

# relative strength aligned with trade
s['rs_aligned'] = ((s['side']==1) & (s['rel_str']>0)) | ((s['side']==-1) & (s['rel_str']<0))

s = s.dropna(subset=['brk_dist','vol_ratio','atr_ratio','gap_pts','pdh','rvol','rel_str']).reset_index(drop=True)

F_D20 = s['brk_dist']  < 0.20
F_VOL = s['vol_ratio'] > 1.30
F_V3  = F_D20 | F_VOL
NYR   = len(s) / 3.5

print(f'N={len(s)} trades  NYR={NYR:.1f}')
print(f'V3 pool (d20|vol): {F_V3.sum()} trades ({F_V3.sum()/3.5:.1f}/yr)')

def sh(w): return round(w.mean()/w.std()*(len(w)/3.5)**0.5, 2) if w.std()>0 else 0

def perm_2x(df_s, flag, n=3000):
    w_act = df_s['r'].copy().astype(float); w_act[flag] *= 2.0; actual = w_act.mean()
    fv = flag.values.copy(); np.random.seed(42); ps = []
    for _ in range(n):
        sh2 = fv.copy(); np.random.shuffle(sh2)
        w = df_s['r'].copy().astype(float); w[sh2] *= 2.0; ps.append(w.mean())
    ps = np.array(ps); beat = 100*(ps<actual).mean(); z = (actual-ps.mean())/ps.std()
    return beat, z

def perm_v3_add(df_s, flag_new, n=3000):
    base = (df_s['brk_dist']<0.20)|(df_s['vol_ratio']>1.30)
    def wt(fn): w=df_s['r'].copy().astype(float); w[base|fn]*=2.0; return w.mean()
    actual = wt(flag_new); fv = flag_new.values.copy(); np.random.seed(42); ps=[]
    for _ in range(n):
        sh2=fv.copy(); np.random.shuffle(sh2)
        ps.append(wt(pd.Series(sh2,index=df_s.index).astype(bool)))
    ps=np.array(ps); beat=100*(ps<actual).mean(); z=(actual-ps.mean())/ps.std()
    return beat, z

def mk(b): return '✓' if b>=95 else ('~' if b>=85 else '✗')

def section(title): print(f'\n{"="*72}\n{title}\n{"="*72}')
def subsection(t): print(f'\n  --- {t} ---')

def profile(series, bins, labels, extra_col=None, extra_label=''):
    print(f'  {"Bucket":<26} {"N":>4} {"N/yr":>5} {"Win%":>6} {"Exp R":>8} {"Total R":>8}', end='')
    if extra_col is not None: print(f'  {extra_label:>14}', end='')
    print(); print('  '+'-'*(74 + (18 if extra_col is not None else 0)))
    for i,(lo,hi) in enumerate(bins):
        mask = (series>=lo)&(series<hi)
        g = s[mask]
        if len(g)==0: continue
        print(f'  {labels[i]:<26} {len(g):>4} {len(g)/3.5:>5.1f} '
              f'{100*(g["r"]>0).mean():>5.1f}% {g["r"].mean():>+8.3f}R {g["r"].sum():>+8.1f}R', end='')
        if extra_col is not None:
            print(f'  {g[extra_col].mean():>+14.3f}', end='')
        print()

def sizing_test(flag, label, vs_v3=True):
    n2x = flag.sum()
    w = s['r'].copy().astype(float); w[flag] *= 2.0
    b2, z2 = perm_2x(s, flag)
    line = f'  {label:<40} N2x={n2x:>3} ({n2x/3.5:.1f}/yr) Exp={w.mean():>+.3f}R Sh={sh(w):.2f} Perm={b2:.1f}% Z={z2:.2f} {mk(b2)}'
    if vs_v3 and (F_V3 | flag).sum() > F_V3.sum():
        bv, zv = perm_v3_add(s, flag)
        extra = F_V3 | flag
        wv = s['r'].copy().astype(float); wv[extra] *= 2.0
        line += f'  | V3+ext: Exp={wv.mean():>+.3f}R Perm={bv:.1f}% {mk(bv)}'
    print(line)

# ════════════════════════════════════════════════════════════════════
# SIGNAL 1 — ATR RATIO (summary from prior run)
# ════════════════════════════════════════════════════════════════════
section('SIGNAL 1: ATR-NORMALIZED OR RANGE  (atr_ratio = OR_range / 20d_mean_OR_range)')
print(f'  atr_ratio median={s["atr_ratio"].median():.2f}  range=[{s["atr_ratio"].min():.2f}, {s["atr_ratio"].max():.2f}]')
profile(s['atr_ratio'],
    [(0,0.75),(0.75,1.0),(1.0,1.25),(1.25,1.5),(1.5,9)],
    ['<0.75× (narrow OR)','0.75–1.0×','1.0–1.25× (avg)','1.25–1.5×','>1.5× (wide OR)'])
subsection('Sizing tests')
sizing_test(s['atr_ratio'] < 0.75,  'atr<0.75 → 2×')
sizing_test(s['atr_ratio'] >= 1.25, 'atr>=1.25 → 2×')
sizing_test((s['atr_ratio']<0.75)|(s['atr_ratio']>=1.25), 'atr<0.75 OR atr>=1.25 → 2×')

# ════════════════════════════════════════════════════════════════════
# SIGNAL 2 — PRE-MARKET GAP
# ════════════════════════════════════════════════════════════════════
section('SIGNAL 2: PRE-MARKET GAP  (today 14:00 open − yesterday session close)')
print(f'  gap_pts: median={s["gap_pts"].median():.1f}  mean={s["gap_pts"].mean():.1f}  '
      f'std={s["gap_pts"].std():.1f}  range=[{s["gap_pts"].min():.0f}, {s["gap_pts"].max():.0f}]')
print(f'  gap_pct_of_OR: median={s["gap_pct_of_or"].median():.2f}  '
      f'aligned with trade: {s["gap_dir_aligned"].sum()} ({s["gap_dir_aligned"].mean()*100:.0f}%)')

subsection('Gap direction vs trade quality')
for lbl, flag in [('gap aligned with trade', s['gap_dir_aligned']),
                  ('gap counter to trade',   s['gap_dir_counter']),
                  ('no/tiny gap (<10pts)',    s['gap_pts'].abs()<10),
                  ('large gap (>30pts)',      s['gap_pts'].abs()>30)]:
    g = s[flag]
    print(f'  {lbl:<30}: N={len(g):>3} ({len(g)/3.5:.1f}/yr) '
          f'WR={100*(g["r"]>0).mean():.1f}% Exp={g["r"].mean():>+.3f}R Total={g["r"].sum():>+.1f}R')

subsection('Gap size relative to OR range vs quality')
profile(s['gap_pct_of_or'],
    [(0,0.10),(0.10,0.25),(0.25,0.50),(0.50,1.0),(1.0,9)],
    ['<10% of OR','10–25%','25–50%','50–100%','>100% of OR (gap > OR)'])

subsection('Sizing tests')
sizing_test(s['gap_pct_of_or'] < 0.25,  'small gap (<25% OR) → 2×')
sizing_test(s['gap_pct_of_or'] < 0.10,  'tiny gap (<10% OR) → 2×')
sizing_test(s['gap_dir_counter'],        'counter-gap (gap opposite trade) → 2×')
sizing_test(s['gap_pts'].abs() < 10,     'near-zero gap (<10pts) → 2×')

# ════════════════════════════════════════════════════════════════════
# SIGNAL 3 — PDH/PDL PROXIMITY
# ════════════════════════════════════════════════════════════════════
section('SIGNAL 3: PDH/PDL PROXIMITY  (does OR break previous day high/low?)')
print(f'  Breaks prior day level: {s["breaks_pd"].sum()} trades ({s["breaks_pd"].sum()/3.5:.1f}/yr, {s["breaks_pd"].mean()*100:.0f}%)')
print(f'  Within prior day range: {s["within_pd"].sum()} trades ({s["within_pd"].sum()/3.5:.1f}/yr, {s["within_pd"].mean()*100:.0f}%)')

subsection('Break vs within prior day range')
for lbl, flag in [('Breaks PDH/PDL (new territory)', s['breaks_pd']),
                  ('Within prior day range',          s['within_pd'])]:
    g = s[flag]
    print(f'  {lbl:<34}: N={len(g):>3} ({len(g)/3.5:.1f}/yr) '
          f'WR={100*(g["r"]>0).mean():.1f}% Exp={g["r"].mean():>+.3f}R Total={g["r"].sum():>+.1f}R')

subsection('How far past PDH/PDL did OR extend?')
profile(s['pd_extension'],
    [(-9,-0.10),(-0.10,0),(0,0.10),(0.10,0.25),(0.25,9)],
    ['Deep inside PD (>10%below)','Within PD (<10%)','Just past (<10% ext)','10–25% ext','>25% ext'])

subsection('Sizing tests')
sizing_test(s['breaks_pd'],   'breaks PDH/PDL → 2×')
sizing_test(s['within_pd'],   'within prior day range → 2×')
sizing_test(s['pd_extension'] > 0.10, 'extends >10% past PDH/PDL → 2×')

# ════════════════════════════════════════════════════════════════════
# SIGNAL 4 — REALIZED VOL REGIME (VIX proxy)
# ════════════════════════════════════════════════════════════════════
section('SIGNAL 4: REALIZED VOL REGIME  (USTEC 20d annualized OR-bar vol as VIX proxy)')
print(f'  rvol: median={s["rvol"].median():.1f}%  range=[{s["rvol"].min():.1f}%, {s["rvol"].max():.1f}%]')
q25 = s['rvol'].quantile(0.25); q50 = s['rvol'].quantile(0.50); q75 = s['rvol'].quantile(0.75)
print(f'  quartiles: Q1={q25:.1f}%  Q2={q50:.1f}%  Q3={q75:.1f}%')

subsection('Vol regime vs trade quality')
profile(s['rvol'],
    [(0,q25),(q25,q50),(q50,q75),(q75,999)],
    [f'Q1 low (<{q25:.0f}%)',f'Q2 ({q25:.0f}–{q50:.0f}%)',
     f'Q3 ({q50:.0f}–{q75:.0f}%)',f'Q4 high (>{q75:.0f}%)'])

subsection('Sizing tests')
sizing_test(s['rvol'] < q25,  f'low vol regime (<{q25:.0f}%) → 2×')
sizing_test(s['rvol'] > q75,  f'high vol regime (>{q75:.0f}%) → 2×')
sizing_test(s['rvol'] < q50,  f'below-median vol → 2×')
sizing_test(s['rvol'] > q50,  f'above-median vol → 2×')

# ════════════════════════════════════════════════════════════════════
# SIGNAL 5 — RELATIVE STRENGTH vs S&P
# ════════════════════════════════════════════════════════════════════
section('SIGNAL 5: RELATIVE STRENGTH vs S&P500  (USTEC OR return − US500 OR return)')
print(f'  rel_str: median={s["rel_str"].median()*100:.3f}%  std={s["rel_str"].std()*100:.3f}%')
print(f'  RS aligned with trade: {s["rs_aligned"].sum()} ({s["rs_aligned"].mean()*100:.0f}%)')
print(f'  USTEC OR return median: {s["ustec_ret"].median()*100:.3f}%')
print(f'  US500 OR return median: {s["s500_ret"].median()*100:.3f}%')

subsection('Relative strength aligned vs counter')
for lbl, flag in [('RS aligned with trade dir',   s['rs_aligned']),
                  ('RS counter to trade dir',      ~s['rs_aligned']),
                  ('Strong RS aligned (top 25%)',  s['rel_str'].abs() > s['rel_str'].abs().quantile(0.75)),
                  ('Weak RS (bottom 25%)',         s['rel_str'].abs() < s['rel_str'].abs().quantile(0.25))]:
    g = s[flag]
    print(f'  {lbl:<34}: N={len(g):>3} ({len(g)/3.5:.1f}/yr) '
          f'WR={100*(g["r"]>0).mean():.1f}% Exp={g["r"].mean():>+.3f}R Total={g["r"].sum():>+.1f}R')

subsection('RS magnitude vs quality')
abs_rs = s['rel_str'].abs() * 100
q50_rs = abs_rs.quantile(0.50); q75_rs = abs_rs.quantile(0.75)
profile(s['rel_str']*100,
    [(-9,-0.10),(-0.10,-0.02),(-0.02,0),(0,0.02),(0.02,0.10),(0.10,9)],
    ['RS<-0.10% (strong counter)','RS -0.10 to -0.02%','RS -0.02 to 0%',
     'RS 0 to 0.02%','RS 0.02 to 0.10%','RS>0.10% (strong aligned)'])

subsection('Sizing tests')
# For RS: "aligned" = USTEC outperforms S&P in trade direction
rs_aligned_strong = ((s['side']==1) & (s['rel_str']>s['rel_str'].quantile(0.60))) | \
                    ((s['side']==-1)& (s['rel_str']<s['rel_str'].quantile(0.40)))
sizing_test(s['rs_aligned'],       'RS aligned with trade → 2×')
sizing_test(rs_aligned_strong,     'RS strongly aligned (top 40%) → 2×')
sizing_test(~s['rs_aligned'],      'RS counter to trade → 2×')

# ════════════════════════════════════════════════════════════════════
# LEADERBOARD
# ════════════════════════════════════════════════════════════════════
section('LEADERBOARD — best single flag per signal (standalone 2× perm)')
print(f'  V1 flat:  Exp=+{s["r"].mean():.3f}R  Sharpe={sh(s["r"]):.2f}  Total=+{s["r"].sum():.1f}R')
w_v3 = s['r'].copy().astype(float); w_v3[F_V3] *= 2.0
print(f'  V3 base:  Exp=+{w_v3.mean():.3f}R  Sharpe={sh(w_v3):.2f}  Total=+{w_v3.sum():.1f}R  N2x={F_V3.sum()}/yr={F_V3.sum()/3.5:.1f}')
print()

candidates = [
    ('S1: atr<0.75',          s['atr_ratio'] < 0.75),
    ('S1: atr>=1.25',         s['atr_ratio'] >= 1.25),
    ('S2: small gap<10pts',   s['gap_pts'].abs() < 10),
    ('S2: small gap<25%OR',   s['gap_pct_of_or'] < 0.25),
    ('S2: counter-gap',       s['gap_dir_counter']),
    ('S3: breaks PDH/PDL',    s['breaks_pd']),
    ('S3: within prior day',  s['within_pd']),
    ('S4: low rvol<Q1',       s['rvol'] < q25),
    ('S4: high rvol>Q3',      s['rvol'] > q75),
    ('S4: above-med rvol',    s['rvol'] > q50),
    ('S5: RS aligned',        s['rs_aligned']),
    ('S5: RS counter',        ~s['rs_aligned']),
]
results = []
for lbl, flag in candidates:
    n2x = flag.sum()
    w = s['r'].copy().astype(float); w[flag] *= 2.0
    b2, z2 = perm_2x(s, flag)
    bv, zv = perm_v3_add(s, flag)
    results.append((b2, lbl, n2x, w.mean(), sh(w), b2, z2, bv, zv))

results.sort(reverse=True)
print(f'  {"Signal":<28} {"N2x":>4} {"Exp R":>7} {"Sh":>5}  {"2× Perm":>8} {"Z":>5}  {"V3+ Perm":>9} {"V3+Z":>6}')
print('  '+'-'*84)
for b2, lbl, n2x, exp, sharpe, _, z2, bv, zv in results:
    vm2 = mk(b2); vmv = mk(bv)
    print(f'  {lbl:<28} {n2x:>4} {exp:>+7.3f} {sharpe:>5.2f}  {b2:>7.1f}% {vm2} {z2:>5.2f}  {bv:>8.1f}% {vmv} {zv:>6.2f}')
