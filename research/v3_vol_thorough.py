"""
Thorough validation of V3: dist<20% OR vol>1.3× → 2% risk, else 1%

Compared against:
  V1 = flat 1% (CLOSEBREAK_VOLFILT baseline)
  V2 = dist<20% → 2%
  V3 = (dist<20% OR vol>1.3×) → 2%

Tests:
  1. Full-period stats
  2. Permutation test (5000 shuffles — shuffle vol_ratio labels)
  3. Walk-forward OOS (5-fold expanding)
  4. Year-by-year
  5. Drawdown & consecutive losses
  6. Concentration check
  7. Monte Carlo (1000 bootstrap paths)
  8. Overlap analysis (how much do d20 and vol signals overlap?)
  9. Vol signal standalone quality within filtered/unfiltered
"""
import sys, io, contextlib
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, build_setups
from orb.configs import CLOSEBREAK_VOLFILT_M30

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
s = s.dropna(subset=['brk_dist','vol_ratio']).reset_index(drop=True)

F_D20 = s['brk_dist']  < 0.20
F_VOL = s['vol_ratio'] > 1.30
F_V3  = F_D20 | F_VOL

NYR = len(s) / 3.5

def w_v1(df_s):
    return df_s['r'].copy().astype(float)

def w_v2(df_s):
    w = df_s['r'].copy().astype(float)
    w[df_s['brk_dist'] < 0.20] *= 2.0
    return w

def w_v3(df_s):
    w = df_s['r'].copy().astype(float)
    w[(df_s['brk_dist'] < 0.20) | (df_s['vol_ratio'] > 1.30)] *= 2.0
    return w

def stats(w, label=''):
    n = len(w); nyr = n/3.5
    m = w.mean(); std = w.std()
    sh = round(m/std*np.sqrt(nyr), 2) if std > 0 else 0
    cum = w.cumsum(); mdd = round((cum - cum.cummax()).min(), 2)
    ml=0; cur=0
    for v in w: cur=cur+1 if v<0 else 0; ml=max(ml, cur)
    return dict(label=label, n=n, nyr=round(nyr,1), wr=round(100*(w>0).mean(),1),
                exp=round(m,3), sh=sh, tot=round(w.sum(),1), mdd=mdd, mcl=ml)

def hdr():
    print(f'  {"Setup":<40} {"N":>4} {"N/yr":>5} {"N2x":>5} {"Win%":>6} '
          f'{"Exp R":>7} {"Sharpe":>7} {"Total R":>8} {"MaxDD":>7} {"MCL":>4}')
    print('  '+'-'*100)

def row(m, n2x='-'):
    print(f'  {m["label"]:<40} {m["n"]:>4} {m["nyr"]:>5.1f} {str(n2x):>5} {m["wr"]:>5.1f}% '
          f'{m["exp"]:>+7.3f} {m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}')

# ════════════════════════════════════════════════════════════════════
print('='*72)
print(f'V3 THOROUGH VALIDATION  |  N={len(s)}  NYR={NYR:.1f}')
print(f'  dist<20%:  N={F_D20.sum()} ({F_D20.sum()/3.5:.1f}/yr)')
print(f'  vol>1.3x:  N={F_VOL.sum()} ({F_VOL.sum()/3.5:.1f}/yr)')
print(f'  overlap (both): N={(F_D20&F_VOL).sum()} ({(F_D20&F_VOL).sum()/3.5:.1f}/yr)')
print(f'  V3 pool (either): N={F_V3.sum()} ({F_V3.sum()/3.5:.1f}/yr)')
print('='*72)

# ════════════════════════════════════════════════════════════════════
# 1. FULL PERIOD
# ════════════════════════════════════════════════════════════════════
print('\n1. FULL-PERIOD STATS')
hdr()
row(stats(w_v1(s), 'V1: flat 1%'), n2x=0)
row(stats(w_v2(s), 'V2: dist<20%→2×'), n2x=F_D20.sum())
row(stats(w_v3(s), 'V3: (dist<20% OR vol>1.3×)→2×'), n2x=F_V3.sum())

# ════════════════════════════════════════════════════════════════════
# 2. PERMUTATION TEST
# ════════════════════════════════════════════════════════════════════
print('\n2. PERMUTATION TESTS (5000 shuffles)')

def perm_v2(n=5000):
    actual = w_v2(s).mean()
    vals = s['brk_dist'].values.copy()
    np.random.seed(42); ps = []
    for _ in range(n):
        tmp = s.copy(); tmp['brk_dist'] = np.random.permutation(vals)
        w = tmp['r'].copy().astype(float); w[tmp['brk_dist']<0.20] *= 2.0
        ps.append(w.mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    print(f'  V2 (shuffle dist):     Beat={beat:.1f}%  Z={z:.2f}  {"✓" if beat>=95 else "✗"}')
    return beat, z

def perm_v3_vol(n=5000):
    """Shuffle only vol_ratio — test whether vol signal adds over V2."""
    actual = w_v3(s).mean()
    vals = s['vol_ratio'].values.copy()
    np.random.seed(42); ps = []
    for _ in range(n):
        tmp = s.copy(); tmp['vol_ratio'] = np.random.permutation(vals)
        w = tmp['r'].copy().astype(float)
        w[(tmp['brk_dist']<0.20)|(tmp['vol_ratio']>1.30)] *= 2.0
        ps.append(w.mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    print(f'  V3 vs V2 (shuffle vol only): Beat={beat:.1f}%  Z={z:.2f}  {"✓" if beat>=95 else "✗"}')
    return beat, z

def perm_v3_both(n=5000):
    """Shuffle both dist and vol — test V3 vs flat."""
    actual = w_v3(s).mean()
    dv = s['brk_dist'].values.copy(); vv = s['vol_ratio'].values.copy()
    np.random.seed(42); ps = []
    for _ in range(n):
        tmp = s.copy()
        tmp['brk_dist']  = np.random.permutation(dv)
        tmp['vol_ratio'] = np.random.permutation(vv)
        w = tmp['r'].copy().astype(float)
        w[(tmp['brk_dist']<0.20)|(tmp['vol_ratio']>1.30)] *= 2.0
        ps.append(w.mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean()) / ps.std()
    print(f'  V3 vs flat (shuffle both):   Beat={beat:.1f}%  Z={z:.2f}  {"✓" if beat>=95 else "✗"}')
    return beat, z

perm_v2()
perm_v3_vol()
perm_v3_both()

# ════════════════════════════════════════════════════════════════════
# 3. WALK-FORWARD OOS
# ════════════════════════════════════════════════════════════════════
print('\n3. WALK-FORWARD OOS (5-fold expanding window)')
n = len(s); fold = n // 5
print(f'  {"Fold":<6} {"Period":<24} {"N":>4} {"N2x_V2":>7} {"N2x_V3":>7} '
      f'{"V1 Exp":>8} {"V2 Exp":>8} {"V3 Exp":>8} {"V3 Sharpe":>10}')
print('  '+'-'*85)
v1_oos=[]; v2_oos=[]; v3_oos=[]
for i in range(5):
    te_s=(i+1)*fold; te_e=min(te_s+fold,n) if i<4 else n
    oos=s.iloc[te_s:te_e].reset_index(drop=True)
    if len(oos)<5: continue
    d20o = oos['brk_dist']<0.20; volo = oos['vol_ratio']>1.30
    wv1=oos['r']; wv2=w_v2(oos); wv3=w_v3(oos)
    nyr=len(oos)/3.5; sh3=round(wv3.mean()/wv3.std()*np.sqrt(nyr),2) if wv3.std()>0 else 0
    t0=str(oos['date'].iloc[0])[:10]; t1=str(oos['date'].iloc[-1])[:10]
    print(f'  Fold {i+1}  {t0}→{t1}  {len(oos):>4} {d20o.sum():>7} {(d20o|volo).sum():>7} '
          f'{wv1.mean():>+8.3f}R {wv2.mean():>+8.3f}R {wv3.mean():>+8.3f}R {sh3:>10.2f}')
    v1_oos.append(wv1.mean()); v2_oos.append(wv2.mean()); v3_oos.append(wv3.mean())

print(f'  {"OOS avg":<36} '
      f'{np.mean(v1_oos):>+8.3f}R {np.mean(v2_oos):>+8.3f}R {np.mean(v3_oos):>+8.3f}R')
print(f'  Folds positive: V1={sum(x>0 for x in v1_oos)}/{len(v1_oos)}  '
      f'V2={sum(x>0 for x in v2_oos)}/{len(v2_oos)}  V3={sum(x>0 for x in v3_oos)}/{len(v3_oos)}')

# ════════════════════════════════════════════════════════════════════
# 4. YEAR-BY-YEAR
# ════════════════════════════════════════════════════════════════════
print('\n4. YEAR-BY-YEAR')
print(f'  {"Year":<5} {"N":>4} {"N2x V2":>7} {"N2x V3":>7} '
      f'{"V1 Exp":>9} {"V2 Exp":>9} {"V3 Exp":>9} {"V3>V2?":>7}')
print('  '+'-'*65)
for yr, g in s.groupby('year'):
    g=g.reset_index(drop=True)
    d20=g['brk_dist']<0.20; vol=g['vol_ratio']>1.30
    e1=w_v1(g).mean(); e2=w_v2(g).mean(); e3=w_v3(g).mean()
    print(f'  {yr:<5} {len(g):>4} {d20.sum():>7} {(d20|vol).sum():>7} '
          f'{e1:>+9.3f}R {e2:>+9.3f}R {e3:>+9.3f}R {"  ✓" if e3>e2 else "  ✗":>7}')

# ════════════════════════════════════════════════════════════════════
# 5. DRAWDOWN ANALYSIS
# ════════════════════════════════════════════════════════════════════
print('\n5. DRAWDOWN & STREAK ANALYSIS')
for fn, lbl in [(w_v1,'V1'),(w_v2,'V2'),(w_v3,'V3')]:
    w=fn(s)
    cum=w.cumsum(); dd=cum-cum.cummax()
    ml=0; cur=0; streaks=[]
    for i,v in enumerate(w):
        if v<0: cur+=1
        else:
            if cur>0: streaks.append(cur)
            cur=0
    if cur>0: streaks.append(cur)
    avg_streak = round(np.mean(streaks),1) if streaks else 0
    print(f'  {lbl}: MaxDD={dd.min():>+.2f}R  '
          f'Longest_loss_streak={max(streaks) if streaks else 0}  '
          f'Avg_loss_streak={avg_streak}  '
          f'N_streaks={len(streaks)}')

# ════════════════════════════════════════════════════════════════════
# 6. CONCENTRATION CHECK
# ════════════════════════════════════════════════════════════════════
print('\n6. CONCENTRATION CHECK')
for fn, lbl in [(w_v1,'V1'),(w_v2,'V2'),(w_v3,'V3')]:
    w=fn(s); tot=w.sum()
    print(f'  {lbl} (total={tot:+.1f}R):')
    for pct in [10,20,50]:
        nn=max(1,round(len(w)*pct/100))
        top=w.nlargest(nn).sum(); rem=tot-top
        flag=' ← FRAGILE' if rem<0 else ''
        print(f'    top {pct:>3}% ({nn:>3} trades): +{top:.1f}R  rem={rem:>+.1f}R{flag}')

# ════════════════════════════════════════════════════════════════════
# 7. MONTE CARLO
# ════════════════════════════════════════════════════════════════════
print('\n7. MONTE CARLO (1000 bootstrap paths)')
np.random.seed(42)
for fn, lbl in [(w_v1,'V1'),(w_v2,'V2'),(w_v3,'V3')]:
    w=fn(s).values
    finals=[]; mdds=[]
    for _ in range(1000):
        path=np.random.choice(w,size=len(w),replace=True).cumsum()
        finals.append(path[-1])
        mdds.append((path-np.maximum.accumulate(path)).min())
    print(f'  {lbl}: p5={np.percentile(finals,5):>+.1f}R  p50={np.percentile(finals,50):>+.1f}R  '
          f'p95={np.percentile(finals,95):>+.1f}R  '
          f'p95_MaxDD={np.percentile(mdds,95):>+.1f}R  '
          f'pos={100*(np.array(finals)>0).mean():.0f}%')

# ════════════════════════════════════════════════════════════════════
# 8. OVERLAP & SIGNAL DECOMPOSITION
# ════════════════════════════════════════════════════════════════════
print('\n8. SIGNAL OVERLAP & DECOMPOSITION')
only_d20 = F_D20 & ~F_VOL
only_vol = ~F_D20 & F_VOL
both     = F_D20 & F_VOL
neither  = ~F_D20 & ~F_VOL

for lbl, flag in [('dist<20% only (not vol)',only_d20),
                  ('vol>1.3× only (not d20)',only_vol),
                  ('both d20 AND vol',       both),
                  ('neither (1× trades)',    neither)]:
    g=s[flag]
    if len(g)==0: continue
    print(f'  {lbl:<28}: N={len(g):>3} ({len(g)/3.5:.1f}/yr)  '
          f'WR={100*(g["r"]>0).mean():.1f}%  Exp={g["r"].mean():>+.3f}R  '
          f'Total={g["r"].sum():>+.1f}R')

# ════════════════════════════════════════════════════════════════════
# 9. SUMMARY
# ════════════════════════════════════════════════════════════════════
print('\n'+'='*72)
print('SUMMARY')
print('='*72)
for fn, lbl, n2x in [(w_v1,'V1 flat 1%',0),(w_v2,'V2 dist<20%→2×',F_D20.sum()),
                      (w_v3,'V3 (d20|vol)→2×',F_V3.sum())]:
    m=stats(fn(s),lbl)
    print(f'  {lbl:<30}: N2x={n2x:>3} ({n2x/3.5:.1f}/yr)  Exp={m["exp"]:>+.3f}R  '
          f'Sharpe={m["sh"]:.2f}  Total={m["tot"]:>+.1f}R  MaxDD={m["mdd"]:>+.2f}R')
