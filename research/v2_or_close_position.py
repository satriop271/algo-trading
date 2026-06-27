"""
Test OR bar close position within range as sizing signal.

OR close position = (or_close - or_low) / or_range
  → 1.0 = closed at high (maximally bullish OR bar)
  → 0.0 = closed at low  (maximally bearish OR bar)
  → 0.5 = closed at midpoint (neutral)

"Strong" OR bar = close in top 20% for LONG (pos > 0.80)
                  OR close in bottom 20% for SHORT (pos < 0.20)

Different from body ratio: a doji can close in top 20% of its range,
and a large bar can close at midpoint. They measure different things.

Tests:
  1. OR close position distribution vs trade quality
  2. As a binary filter (replace or supplement body ratio)
  3. As a V2 second-layer for 3× sizing
  4. Multi-layer framework: 1× / 2× (dist<20%) / 3× (dist<20% + strong close pos)
  5. Permutation test on the 3× tier
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups, analyze
from orb.configs import CLOSEBREAK_VOLFILT_M30

BASE = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

with contextlib.redirect_stdout(io.StringIO()):
    s = build_setups(df, BASE)

s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

df2 = df.copy(); df2['_hour'] = df2.index.hour

# ── compute per-day features ──────────────────────────────────────
brk_dist = {}; or_close_pos = {}

for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)

    # breakout dist
    if b1['close'] > ob['high']:
        brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:
        brk_dist[day_ts] = 0.0

    # OR close position: 0=closed at low, 1=closed at high
    or_close_pos[day_ts] = (ob['close'] - ob['low']) / or_range

s['day_ts']       = s['date'].apply(pd.Timestamp)
s['brk_dist']     = s['day_ts'].map(brk_dist)
s['or_close_pos'] = s['day_ts'].map(or_close_pos)
s = s.dropna(subset=['brk_dist', 'or_close_pos']).reset_index(drop=True)

# "strong" = OR bar closed in direction of trade
# LONG: close near top (pos > threshold)
# SHORT: close near bottom (pos < 1 - threshold)
def strong_close_pos(df_s, threshold):
    return ((df_s['side'] == 1) & (df_s['or_close_pos'] > (1 - threshold))) | \
           ((df_s['side'] == -1) & (df_s['or_close_pos'] < threshold))

def apply_v2(df_s):
    w = df_s['r'].copy().astype(float)
    w[df_s['brk_dist'] < 0.20] *= 2.0
    return w

def apply_v3(df_s, second_flag, boost3=3.0):
    w = df_s['r'].copy().astype(float)
    tier3 = (df_s['brk_dist'] < 0.20) & second_flag
    tier2 = (df_s['brk_dist'] < 0.20) & ~second_flag
    w[tier3] *= boost3; w[tier2] *= 2.0
    return w

def stats(w, label=''):
    nyr = len(w)/3.5; m = w.mean(); std = w.std()
    sh = round(m/std*np.sqrt(nyr),2) if std>0 else 0
    cum = w.cumsum(); mdd = round((cum-cum.cummax()).min(),2)
    ml=0; cur=0
    for v in w:
        cur=cur+1 if v<0 else 0; ml=max(ml,cur)
    return {'label':label,'n':len(w),'exp':round(m,3),'wr':round(100*(w>0).mean(),1),
            'sharpe':sh,'total':round(w.sum(),1),'mdd':mdd,'mcl':ml}

def hdr():
    print(f'  {"Setup":<45} {"N3x":>4} {"Exp R":>7} {"Win%":>6} {"Sharpe":>7} {"Total R":>8} {"MaxDD":>7} {"MCL":>4}')
    print('  '+'-'*92)

def row(m, n3='-'):
    print(f'  {m["label"]:<45} {str(n3):>4} {m["exp"]:>+7.3f} {m["wr"]:>5.1f}% '
          f'{m["sharpe"]:>7.2f} {m["total"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}')

def perm(df_s, flag, n=2000, label=''):
    actual = apply_v3(df_s, flag).mean()
    flag_vals = flag.values.copy()
    np.random.seed(42)
    perms = []
    for _ in range(n):
        sh = flag_vals.copy(); np.random.shuffle(sh)
        tmp = df_s.copy(); tmp['_f'] = sh
        perms.append(apply_v3(tmp, tmp['_f']).mean())
    perms = np.array(perms)
    beat = 100*(perms < actual).mean()
    z = (actual - perms.mean()) / perms.std()
    print(f'  Perm {label}: Z={z:.2f}  Beat={beat:.1f}%  {"✓" if beat>=95 else "✗"}')
    return beat, z

# ════════════════════════════════════════════════════════════════════
# 1. OR CLOSE POSITION DISTRIBUTION
# ════════════════════════════════════════════════════════════════════
print('='*72)
print('1. OR CLOSE POSITION — distribution vs trade quality')
print('   close_pos=1.0: OR closed at high  |  0.0: at low  |  0.5: midpoint')
print('   "strong aligned": LONG + pos>0.8, or SHORT + pos<0.2')
print('='*72)

print(f'\n  All {len(s)} trades — OR close position bins:')
print(f'  {"Bin":<20}  {"N":>4}  {"Win%":>6}  {"Exp R":>8}  {"Total R":>8}')
print('  '+'-'*52)
# bins of close_pos regardless of direction
for lo, hi, lbl in [(0,0.2,'0.0–0.2 (near low)'),
                    (0.2,0.4,'0.2–0.4'),
                    (0.4,0.6,'0.4–0.6 (middle)'),
                    (0.6,0.8,'0.6–0.8'),
                    (0.8,1.01,'0.8–1.0 (near high)')]:
    g = s[(s['or_close_pos']>=lo)&(s['or_close_pos']<hi)]
    if len(g):
        print(f'  {lbl:<20}  {len(g):>4}  {100*(g["r"]>0).mean():>5.1f}%  '
              f'{g["r"].mean():>+8.3f}R  {g["r"].sum():>+8.1f}R')

print(f'\n  Aligned (close_pos in trade direction) vs not:')
for lbl, threshold in [('top/bot 10%',0.10),('top/bot 20%',0.20),('top/bot 30%',0.30),
                        ('top/bot 40%',0.40),('top/bot 50%',0.50)]:
    strong = strong_close_pos(s, threshold)
    g_s = s[strong]; g_w = s[~strong]
    print(f'  {lbl:<14}: strong N={len(g_s):>3} Win%={100*(g_s["r"]>0).mean():.0f}% '
          f'Exp={g_s["r"].mean():>+.3f}R  |  weak N={len(g_w):>3} '
          f'Win%={100*(g_w["r"]>0).mean():.0f}% Exp={g_w["r"].mean():>+.3f}R')

# ════════════════════════════════════════════════════════════════════
# 2. AS A FILTER (replace/add to body ratio)
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('2. OR CLOSE POSITION AS A FILTER (binary — skip weak closes)')
print('='*72)
hdr()
row(stats(s['r'], 'baseline (current filters)'))
for thresh in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
    flag = strong_close_pos(s, thresh)
    g = s[flag]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cfg = {**BASE, 'min_or_close_pos': thresh}  # hypothetical
    w = g['r']
    m = stats(w, f'filter: strong close pos >{int((1-thresh)*100)}% / <{int(thresh*100)}%')
    m['n'] = len(g)
    row(m, n3=f'{len(g)}tr')

# ════════════════════════════════════════════════════════════════════
# 3. WITHIN dist<20% — does close position predict quality?
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('3. OR CLOSE POSITION WITHIN dist<20% GROUP')
print('='*72)
d20 = s[s['brk_dist'] < 0.20]
print(f'  dist<20% trades: {len(d20)}')
print(f'\n  {"Group":<35}  {"N":>4}  {"Win%":>6}  {"Exp R":>8}  {"Total R":>8}')
print('  '+'-'*58)
for thresh in [0.10, 0.20, 0.30]:
    strong = strong_close_pos(d20, thresh)
    g_s = d20[strong]; g_w = d20[~strong]
    print(f'  strong (top/bot {int(thresh*100)}%) aligned     {len(g_s):>4}  '
          f'{100*(g_s["r"]>0).mean():>5.1f}%  {g_s["r"].mean():>+8.3f}R  {g_s["r"].sum():>+8.1f}R')
    print(f'  weak  (top/bot {int(thresh*100)}%) not aligned  {len(g_w):>4}  '
          f'{100*(g_w["r"]>0).mean():>5.1f}%  {g_w["r"].mean():>+8.3f}R  {g_w["r"].sum():>+8.1f}R')
    print()

# ════════════════════════════════════════════════════════════════════
# 4. MULTI-LAYER SIZING: 1× / 2× / 3×
# ════════════════════════════════════════════════════════════════════
print('='*72)
print('4. MULTI-LAYER SIZING: 1% / 2% (dist<20%) / 3% (dist<20% + strong close pos)')
print('='*72)
hdr()
row(stats(s['r'],      'flat 1%'))
row(stats(apply_v2(s), 'V2: dist<20%→2×'), n3=(s['brk_dist']<0.20).sum())

print()
for thresh in [0.10, 0.15, 0.20, 0.25, 0.30]:
    flag = strong_close_pos(s, thresh)
    n3 = ((s['brk_dist']<0.20) & flag).sum()
    lbl = f'V3: +strong_pos>{int((1-thresh)*100)}% → 3×  (n3={n3})'
    row(stats(apply_v3(s, flag), lbl), n3=n3)

# ════════════════════════════════════════════════════════════════════
# 5. PERMUTATION TEST on best V3 candidates
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('5. PERMUTATION TEST (2000 shuffles)')
print('='*72)
for thresh in [0.20, 0.25, 0.30]:
    flag = strong_close_pos(s, thresh)
    perm(s, flag, label=f'strong_pos top/bot {int(thresh*100)}%')

# ════════════════════════════════════════════════════════════════════
# 6. WALK-FORWARD OOS for best V3
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('6. WALK-FORWARD OOS — V3 with strong_pos top/bot 20%')
print('='*72)
flag_best = strong_close_pos(s, 0.20)
n_total = len(s); fold_size = n_total // 5
print(f'  {"Fold":<6}  {"OOS period":<24}  {"N":>4}  {"N3x":>5}  '
      f'{"flat Exp":>9}  {"V2 Exp":>8}  {"V3 Exp":>8}  {"V3 Sh":>7}')
print('  '+'-'*80)
for fold in range(5):
    te_s = (fold+1)*fold_size
    te_e = min(te_s+fold_size, n_total) if fold<4 else n_total
    oos = s.iloc[te_s:te_e]
    flag_oos = strong_close_pos(oos, 0.20)
    wf = oos['r']; w2 = apply_v2(oos); w3 = apply_v3(oos, flag_oos)
    n3 = ((oos['brk_dist']<0.20) & flag_oos).sum()
    nyr = len(oos)/3.5
    sh3 = round(w3.mean()/w3.std()*np.sqrt(nyr),2) if w3.std()>0 else 0
    t0 = str(oos['date'].iloc[0])[:10]; t1 = str(oos['date'].iloc[-1])[:10]
    print(f'  Fold {fold+1}  {t0}→{t1}  {len(oos):>4}  {n3:>5}  '
          f'{wf.mean():>+9.3f}R  {w2.mean():>+8.3f}R  {w3.mean():>+8.3f}R  {sh3:>7.2f}')

# ════════════════════════════════════════════════════════════════════
# 7. YEAR-BY-YEAR
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('7. YEAR-BY-YEAR: flat vs V2 vs V3(strong_pos 20%)')
print('='*72)
print(f'  {"Year":<6}  {"N":>4}  {"N2x":>5}  {"N3x":>5}  '
      f'{"flat Exp":>10}  {"V2 Exp":>9}  {"V3 Exp":>9}')
print('  '+'-'*62)
for yr, g in s.groupby('year'):
    g = g.copy()
    flag_yr = strong_close_pos(g, 0.20)
    n2 = (g['brk_dist']<0.20).sum()
    n3 = ((g['brk_dist']<0.20) & flag_yr).sum()
    print(f'  {yr:<6}  {len(g):>4}  {n2:>5}  {n3:>5}  '
          f'{g["r"].mean():>+10.3f}R  {apply_v2(g).mean():>+9.3f}R  '
          f'{apply_v3(g, flag_yr).mean():>+9.3f}R')

# ════════════════════════════════════════════════════════════════════
# 8. CLOSE POSITION AS STANDALONE FILTER (without dist threshold)
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('8. CLOSE POSITION STANDALONE — does it improve the base strategy?')
print('   (independent of dist, used as a pre-filter like body ratio)')
print('='*72)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    analyze(s, df, sc, label='baseline', cfg=BASE)
out = buf.getvalue()
for line in out.split('\n'):
    if any(k in line for k in ['Full-period','Walk-forward','Beat','WARNING','Concentration']):
        print(' ', line)
