"""
Test each filter as an independent signal across ALL trades — not gated by dist<20%.

Three angles per filter:
  1. As a standalone entry FILTER (skip trades that don't pass)
  2. As an independent 2× sizing signal (all trades, boost when flag true)
  3. Combined with dist<20% as OR logic: boost if dist<20% OR flag
  4. Combined with dist<20% as AND logic: boost only if dist<20% AND flag (= prior V3)

Plus: combination filters (body>0.30 AND or_range>80 etc.)

All with permutation test.
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

SPREAD = 1.7

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)
with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

df2 = df.copy(); df2['_hour'] = df2.index.hour
_or_vol = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
_or_vol.index = pd.to_datetime(_or_vol.index)
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

brk_dist = {}; body_ratios = {}; or_ranges = {}; stop_dists = {}

for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)
    body_ratios[day_ts] = abs(ob['close'] - ob['open']) / or_range
    or_ranges[day_ts]   = or_range
    stop_dists[day_ts]  = 0.35 * or_range
    if b1['close'] > ob['high']:
        brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:
        brk_dist[day_ts] = 0.0

s['day_ts']       = s['date'].apply(pd.Timestamp)
s['brk_dist']     = s['day_ts'].map(brk_dist)
s['body_ratio']   = s['day_ts'].map(body_ratios)
s['or_range']     = s['day_ts'].map(or_ranges)
s['vol_ratio']    = s['day_ts'].map(_vol_ratio.to_dict())
s['stop_dist_est']= s['day_ts'].map(stop_dists)
s = s.dropna(subset=['brk_dist','body_ratio','or_range','vol_ratio']).reset_index(drop=True)

NBASE = len(s)
NYR   = NBASE / 3.5

def metrics(w, n_trades=None):
    n = n_trades or len(w)
    nyr = n / 3.5
    m = w.mean(); std = w.std()
    sh = round(m/std*np.sqrt(nyr),2) if std>0 else 0
    cum = w.cumsum(); mdd = round((cum-cum.cummax()).min(),2)
    ml=0; cur=0
    for v in w:
        cur = cur+1 if v<0 else 0; ml = max(ml,cur)
    return dict(n=len(w), nyr=round(len(w)/3.5,1), wr=round(100*(w>0).mean(),1),
                exp=round(m,3), sh=sh, tot=round(w.sum(),1), mdd=mdd, mcl=ml)

def hdr(title):
    print(f'\n  {title}')
    print(f'  {"Setup":<48} {"N":>4} {"N/yr":>5} {"Win%":>6} '
          f'{"Exp R":>7} {"Sharpe":>7} {"Total R":>8} {"MaxDD":>7} {"MCL":>4}')
    print('  '+'-'*100)

def row(label, m):
    print(f'  {label:<48} {m["n"]:>4} {m["nyr"]:>5.1f} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}')

def perm_filter(g, n=2000):
    """Permutation: shuffle which trades are included, same N."""
    actual = g['r'].mean()
    np.random.seed(42)
    ps = [s.sample(len(g), replace=False)['r'].mean() for _ in range(n)]
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    return beat, z

def perm_sizing(df_s, flag, boost=2.0, n=2000):
    """Permutation: shuffle flag labels, measure weighted mean R."""
    w_actual = df_s['r'].copy().astype(float)
    w_actual[flag] *= boost
    actual = w_actual.mean()
    fv = flag.values.copy()
    np.random.seed(42)
    ps = []
    for _ in range(n):
        sh = fv.copy(); np.random.shuffle(sh)
        w = df_s['r'].copy().astype(float)
        w[sh] *= boost
        ps.append(w.mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    return beat, z

def perm_v2_combined(df_s, flag2, boost_d=2.0, boost_f=2.0, logic='or', n=2000):
    """flag2 = second signal. dist<20% always at boost_d. flag2 adds boost_f (or/and logic)."""
    d20 = df_s['brk_dist'] < 0.20
    def weighted(f2):
        w = df_s['r'].copy().astype(float)
        if logic == 'or':
            w[d20 | f2] *= boost_f
        else:  # and
            w[d20 & f2] *= boost_f; w[d20 & ~f2] *= boost_d
        return w.mean()
    actual = weighted(flag2)
    fv = flag2.values.copy()
    np.random.seed(42)
    ps = [weighted(pd.Series(np.random.permutation(fv), index=df_s.index).astype(bool))
          for _ in range(n)]
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    return beat, z

def pmark(beat, z):
    s = '✓' if beat>=95 else ('~' if beat>=85 else '✗')
    return f'Perm={beat:.1f}% Z={z:.2f} {s}'

print('='*72)
print(f'INDEPENDENT FILTER SWEEP  |  N={NBASE} trades  |  baseline flat 1%')
m0 = metrics(s['r']); print(f'  flat: Exp=+{m0["exp"]}R  Sharpe={m0["sh"]}  Total=+{m0["tot"]}R')
d20_flag = s['brk_dist'] < 0.20
w_v2 = s['r'].copy().astype(float); w_v2[d20_flag] *= 2
m2 = metrics(w_v2); print(f'  V2  : Exp=+{m2["exp"]}R  Sharpe={m2["sh"]}  Total=+{m2["tot"]}R')
print('='*72)

# ════════════════════════════════════════════════════════════════════
# ANGLE 1: STANDALONE FILTER (entry gate, not sizing)
# ════════════════════════════════════════════════════════════════════
hdr('1. STANDALONE FILTER — require flag to enter (no sizing change)')
row('flat baseline (all 198)', m0)
row('V2 baseline (dist<20%→2×)', m2)

candidates_filter = [
    ('body > 0.25', s['body_ratio'] > 0.25),
    ('body > 0.30', s['body_ratio'] > 0.30),
    ('body > 0.35', s['body_ratio'] > 0.35),
    ('body > 0.40', s['body_ratio'] > 0.40),
    ('body 0.30–0.70', (s['body_ratio'] > 0.30) & (s['body_ratio'] < 0.70)),
    ('body 0.20–0.70 (cap strong)', s['body_ratio'] < 0.70),
    ('or_range > 60', s['or_range'] > 60),
    ('or_range > 70', s['or_range'] > 70),
    ('or_range > 80', s['or_range'] > 80),
    ('or_range < 70 (small OR)', s['or_range'] < 70),
    ('vol < 1.0×', s['vol_ratio'] < 1.0),
    ('vol > 1.0×', s['vol_ratio'] > 1.0),
    ('vol 0.8–1.6×', (s['vol_ratio'] > 0.8) & (s['vol_ratio'] < 1.6)),
    ('body>0.30 AND or>60',  (s['body_ratio'] > 0.30) & (s['or_range'] > 60)),
    ('body>0.30 AND or>80',  (s['body_ratio'] > 0.30) & (s['or_range'] > 80)),
    ('body<0.70 AND or>60',  (s['body_ratio'] < 0.70) & (s['or_range'] > 60)),
]

for lbl, flag in candidates_filter:
    g = s[flag]
    if len(g) < 10: continue
    m = metrics(g['r'])
    beat, z = perm_filter(g)
    print(f'  {lbl:<48} {m["n"]:>4} {m["nyr"]:>5.1f} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}'
          f'  {pmark(beat,z)}')

# ════════════════════════════════════════════════════════════════════
# ANGLE 2: INDEPENDENT 2× SIZING (flag → 2×, all trades)
# ════════════════════════════════════════════════════════════════════
hdr('2. INDEPENDENT 2× SIZING — flag on ALL trades (no dist condition)')

candidates_sizing = [
    ('dist<20% → 2× (V2 reference)', d20_flag),
    ('body > 0.30 → 2×', s['body_ratio'] > 0.30),
    ('body > 0.35 → 2×', s['body_ratio'] > 0.35),
    ('body > 0.40 → 2×', s['body_ratio'] > 0.40),
    ('body < 0.70 → 2× (cap strong)', s['body_ratio'] < 0.70),
    ('body 0.30–0.70 → 2×', (s['body_ratio'] > 0.30) & (s['body_ratio'] < 0.70)),
    ('or_range > 60 → 2×', s['or_range'] > 60),
    ('or_range > 70 → 2×', s['or_range'] > 70),
    ('or_range > 80 → 2×', s['or_range'] > 80),
    ('or_range < 60 → 2× (small OR)', s['or_range'] < 60),
    ('vol > 1.0× → 2×', s['vol_ratio'] > 1.0),
    ('vol > 1.3× → 2×', s['vol_ratio'] > 1.3),
    ('vol < 1.0× → 2×', s['vol_ratio'] < 1.0),
    ('body>0.30 AND or>60 → 2×', (s['body_ratio'] > 0.30) & (s['or_range'] > 60)),
    ('body>0.30 AND or>80 → 2×', (s['body_ratio'] > 0.30) & (s['or_range'] > 80)),
    ('body<0.70 AND or>60 → 2×', (s['body_ratio'] < 0.70) & (s['or_range'] > 60)),
]

for lbl, flag in candidates_sizing:
    w = s['r'].copy().astype(float); w[flag] *= 2.0
    m = metrics(w)
    beat, z = perm_sizing(s, flag, boost=2.0)
    print(f'  {lbl:<48} {m["n"]:>4} {m["nyr"]:>5.1f} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}'
          f'  {pmark(beat,z)}')

# ════════════════════════════════════════════════════════════════════
# ANGLE 3: COMBINED WITH dist<20% — OR LOGIC (widen the 2× pool)
# ════════════════════════════════════════════════════════════════════
hdr('3. OR LOGIC — 2× if dist<20% OR flag (widens boost pool)')

candidates_or = [
    ('dist<20% OR body>0.30', s['body_ratio'] > 0.30),
    ('dist<20% OR body>0.40', s['body_ratio'] > 0.40),
    ('dist<20% OR or_range>80', s['or_range'] > 80),
    ('dist<20% OR or_range>70', s['or_range'] > 70),
    ('dist<20% OR vol>1.3×', s['vol_ratio'] > 1.3),
    ('dist<20% OR (body>0.30 AND or>60)', (s['body_ratio']>0.30)&(s['or_range']>60)),
]

for lbl, flag2 in candidates_or:
    combined = d20_flag | flag2
    w = s['r'].copy().astype(float); w[combined] *= 2.0
    m = metrics(w)
    beat, z = perm_v2_combined(s, flag2, boost_f=2.0, logic='or')
    n2x = combined.sum()
    print(f'  {lbl:<48} {m["n"]:>4} {m["nyr"]:>5.1f} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}'
          f'  N2x={n2x}  {pmark(beat,z)}')

# ════════════════════════════════════════════════════════════════════
# ANGLE 4: COMBINED WITH dist<20% — ADDITIVE (1%/2%/3%)
# ════════════════════════════════════════════════════════════════════
hdr('4. ADDITIVE — dist<20%→2× PLUS flag adds another 1× (→3× total)')

candidates_add = [
    ('dist<20%+body>0.30→3×', s['body_ratio'] > 0.30),
    ('dist<20%+body>0.35→3×', s['body_ratio'] > 0.35),
    ('dist<20%+body>0.40→3×', s['body_ratio'] > 0.40),
    ('dist<20%+body<0.70→3×', s['body_ratio'] < 0.70),
    ('dist<20%+or>70→3×', s['or_range'] > 70),
    ('dist<20%+or>80→3×', s['or_range'] > 80),
    ('dist<20%+vol>1.3×→3×', s['vol_ratio'] > 1.3),
    ('dist<20%+(body>0.30 AND or>60)→3×', (s['body_ratio']>0.30)&(s['or_range']>60)),
    ('dist<20%+(body>0.30 AND or>80)→3×', (s['body_ratio']>0.30)&(s['or_range']>80)),
]

for lbl, flag2 in candidates_add:
    t3 = d20_flag & flag2; t2 = d20_flag & ~flag2
    w = s['r'].copy().astype(float)
    w[t3] *= 3.0; w[t2] *= 2.0
    m = metrics(w)
    beat, z = perm_v2_combined(s, flag2, boost_d=2.0, boost_f=3.0, logic='and')
    n3 = t3.sum()
    print(f'  {lbl:<48} {m["n"]:>4} {m["nyr"]:>5.1f} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}'
          f'  N3x={n3}  {pmark(beat,z)}')

# ════════════════════════════════════════════════════════════════════
# TOP CANDIDATES: year-by-year for anything that beat 85%+
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('5. YEAR-BY-YEAR for top candidates (beat ≥85% perm)')
print('='*72)
top = {
    'flat 1%':        lambda g: g['r'],
    'V2 dist<20%→2×': lambda g: g['r'].where(~(g['brk_dist']<0.20), g['r']*2),
}
# will populate dynamically after seeing results — hardcode likely winners
top_cands = [
    ('body 0.20–0.70 filter',  lambda g: g[g['body_ratio']<0.70]['r']),
    ('body<0.70 → 2×',         lambda g: g['r'].where(~(g['body_ratio']<0.70), g['r']*2)),
    ('or_range<60 → 2×',       lambda g: g['r'].where(~(g['or_range']<60), g['r']*2)),
    ('body>0.30 AND or>60 →2×',lambda g: g['r'].where(
        ~((g['body_ratio']>0.30)&(g['or_range']>60)), g['r']*2)),
]
print(f'  {"Year":<6} {"N":>4}  ', end='')
lbls = ['flat','V2','b<0.70 filt','b<0.70 2×','or<60 2×','b>0.30+or>60 2×']
for l in lbls: print(f'{l:>16}', end='')
print()
print('  '+'-'*110)
for yr, g in s.groupby('year'):
    g = g.copy()
    vals = [
        g['r'].mean(),
        g['r'].where(~(g['brk_dist']<0.20), g['r']*2).mean(),
        g[g['body_ratio']<0.70]['r'].mean() if (g['body_ratio']<0.70).any() else float('nan'),
        g['r'].where(~(g['body_ratio']<0.70), g['r']*2).mean(),
        g['r'].where(~(g['or_range']<60), g['r']*2).mean(),
        g['r'].where(~((g['body_ratio']>0.30)&(g['or_range']>60)), g['r']*2).mean(),
    ]
    print(f'  {yr:<6} {len(g):>4}  ', end='')
    for v in vals: print(f'{v:>+16.3f}', end='')
    print()
