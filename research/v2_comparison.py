"""
Head-to-head comparison: V1 / V2 / new candidates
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

s['r']    = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
s['year'] = s['date'].apply(lambda d: d.year)

df2 = df.copy(); df2['_hour'] = df2.index.hour
_or_vol = df2[df2['_hour']==14].groupby(df2[df2['_hour']==14].index.date)['volume'].first()
_or_vol.index = pd.to_datetime(_or_vol.index)
_vol_ratio = _or_vol / _or_vol.rolling(20).median().shift(1)

brk_dist = {}; body_ratios = {}

for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour'] >= 14].sort_index()
    if len(sess) < 2: continue
    ob = sess.iloc[0]; b1 = sess.iloc[1]
    or_range = ob['high'] - ob['low']
    if or_range == 0: continue
    day_ts = pd.Timestamp(day)
    body_ratios[day_ts] = abs(ob['close'] - ob['open']) / or_range
    if b1['close'] > ob['high']:
        brk_dist[day_ts] = (b1['close'] - ob['high']) / or_range
    elif b1['close'] < ob['low']:
        brk_dist[day_ts] = (ob['low'] - b1['close']) / or_range
    else:
        brk_dist[day_ts] = 0.0

s['day_ts']     = s['date'].apply(pd.Timestamp)
s['brk_dist']   = s['day_ts'].map(brk_dist)
s['body_ratio'] = s['day_ts'].map(body_ratios)
s['vol_ratio']  = s['day_ts'].map(_vol_ratio.to_dict())
s = s.dropna(subset=['brk_dist','body_ratio','vol_ratio']).reset_index(drop=True)

F_D20  = s['brk_dist']  < 0.20
F_BODY = s['body_ratio'] < 0.70
F_VOL  = s['vol_ratio']  > 1.30

def make_w(mode):
    w = s['r'].copy().astype(float)
    if mode == 'V1':   return w
    if mode == 'V2':   w[F_D20] *= 2.0; return w
    if mode == 'body': w[F_BODY] *= 2.0; return w
    if mode == 'vol':  w[F_VOL]  *= 2.0; return w
    if mode == 'V2|vol':   w[F_D20 | F_VOL] *= 2.0; return w
    if mode == 'V2|body':  w[F_D20 | F_BODY] *= 2.0; return w
    if mode == 'body&vol': w[F_BODY & F_VOL] *= 2.0; return w
    if mode == 'V2+body3x':
        w[F_D20 & F_BODY] *= 3.0; w[F_D20 & ~F_BODY] *= 2.0; return w
    if mode == 'V2+bv3x':
        t3 = F_D20 & (F_BODY | F_VOL); w[t3] *= 3.0; w[F_D20 & ~t3] *= 2.0; return w

def stats(w, label, n_boosted=None):
    nyr = len(w)/3.5; m = w.mean(); std = w.std()
    sh = round(m/std*np.sqrt(nyr),2) if std>0 else 0
    cum = w.cumsum(); mdd = round((cum-cum.cummax()).min(),2)
    ml=0; cur=0
    for v in w: cur=cur+1 if v<0 else 0; ml=max(ml,cur)
    return dict(label=label, nb=n_boosted, exp=round(m,3), wr=round(100*(w>0).mean(),1),
                sh=sh, tot=round(w.sum(),1), mdd=mdd, mcl=ml)

def perm(mode, flag_key, n=5000):
    actual = make_w(mode).mean()
    np.random.seed(42); ps = []
    for _ in range(n):
        tmp = s.copy()
        if flag_key == 'dist':   tmp['brk_dist']   = np.random.permutation(s['brk_dist'].values)
        elif flag_key == 'body': tmp['body_ratio']  = np.random.permutation(s['body_ratio'].values)
        elif flag_key == 'vol':  tmp['vol_ratio']   = np.random.permutation(s['vol_ratio'].values)
        elif flag_key == 'bv':
            tmp['body_ratio'] = np.random.permutation(s['body_ratio'].values)
            tmp['vol_ratio']  = np.random.permutation(s['vol_ratio'].values)
        # recompute flags and apply
        d20  = tmp['brk_dist']  < 0.20
        body = tmp['body_ratio'] < 0.70
        vol  = tmp['vol_ratio']  > 1.30
        w = tmp['r'].copy().astype(float)
        if mode == 'V2':       w[d20]  *= 2.0
        elif mode == 'body':   w[body] *= 2.0
        elif mode == 'vol':    w[vol]  *= 2.0
        elif mode == 'V2|vol': w[d20|vol] *= 2.0
        elif mode == 'V2|body':w[d20|body]*= 2.0
        elif mode == 'body&vol':w[body&vol]*=2.0
        elif mode == 'V2+body3x':
            w[d20&body]*=3.0; w[d20&~body]*=2.0
        elif mode == 'V2+bv3x':
            t3=d20&(body|vol); w[t3]*=3.0; w[d20&~t3]*=2.0
        ps.append(w.mean())
    ps = np.array(ps)
    beat = 100*(ps < actual).mean()
    z = (actual - ps.mean())/ps.std()
    return beat, z

def wf(mode):
    n=len(s); fold=n//5; res=[]
    for i in range(5):
        te_s=(i+1)*fold; te_e=min(te_s+fold,n) if i<4 else n
        oos=s.iloc[te_s:te_e].reset_index(drop=True)
        if len(oos)<5: continue
        d20  = oos['brk_dist']  < 0.20
        body = oos['body_ratio'] < 0.70
        vol  = oos['vol_ratio']  > 1.30
        w = oos['r'].copy().astype(float)
        if mode == 'V1':   pass
        elif mode == 'V2': w[d20]*=2.0
        elif mode == 'body': w[body]*=2.0
        elif mode == 'vol':  w[vol]*=2.0
        elif mode == 'V2|vol': w[d20|vol]*=2.0
        elif mode == 'V2|body':w[d20|body]*=2.0
        elif mode == 'V2+body3x': w[d20&body]*=3.0; w[d20&~body]*=2.0
        elif mode == 'V2+bv3x':
            t3=d20&(body|vol); w[t3]*=3.0; w[d20&~t3]*=2.0
        nyr=len(oos)/3.5; m=w.mean(); std=w.std()
        sh=round(m/std*np.sqrt(nyr),2) if std>0 else 0
        res.append(m)
    return round(np.mean(res),3), sum(r>0 for r in res), len(res)

# ── N boosted per mode ────────────────────────────────────────────
nb = {
    'V1':       0,
    'V2':       F_D20.sum(),
    'body':     F_BODY.sum(),
    'vol':      F_VOL.sum(),
    'V2|vol':   (F_D20|F_VOL).sum(),
    'V2|body':  (F_D20|F_BODY).sum(),
    'body&vol': (F_BODY&F_VOL).sum(),
    'V2+body3x':F_D20.sum(),
    'V2+bv3x':  F_D20.sum(),
}

modes = [
    ('V1',        'dist',  'V1: flat 1%'),
    ('V2',        'dist',  'V2: dist<20%→2×'),
    ('body',      'body',  'body<0.70→2×'),
    ('vol',       'vol',   'vol>1.3×→2×'),
    ('V2|vol',    'vol',   'V2 OR vol>1.3×→2×'),
    ('V2|body',   'body',  'V2 OR body<0.70→2×'),
    ('body&vol',  'bv',    '(body<0.70 AND vol>1.3×)→2×'),
    ('V2+body3x', 'body',  'V2→2× + body<0.70→3×'),
    ('V2+bv3x',   'bv',    'V2→2× + (body|vol)→3×'),
]

print('='*100)
print('HEAD-TO-HEAD: V1 / V2 / new candidates')
print('='*100)

# full period table
print(f'\n{"Setup":<42} {"N2x+":>5} {"Exp R":>7} {"Win%":>6} {"Sharpe":>7} '
      f'{"Total R":>8} {"MaxDD":>7} {"MCL":>4}  {"Perm":>8}  {"Z":>5}  {"OOS avg":>8}  {"OOS+":>5}')
print('-'*120)

for mode, fk, lbl in modes:
    w  = make_w(mode)
    m  = stats(w, lbl, nb[mode])
    bt, z = perm(mode, fk)
    oos_avg, oos_pos, oos_n = wf(mode)
    valid = '✓' if bt>=95 else ('~' if bt>=85 else '✗')
    print(f'{lbl:<42} {nb[mode]:>5} {m["exp"]:>+7.3f} {m["wr"]:>5.1f}% '
          f'{m["sh"]:>7.2f} {m["tot"]:>+8.1f}R {m["mdd"]:>+7.2f}R {m["mcl"]:>4}  '
          f'{bt:>6.1f}% {valid}  {z:>5.2f}  {oos_avg:>+8.3f}R  {oos_pos}/{oos_n}')

# year-by-year
print(f'\nYEAR-BY-YEAR  (Exp R per trade)')
col_modes = ['V1','V2','body','vol','V2|vol','V2|body','V2+body3x']
col_lbls  = ['V1','V2','body→2×','vol→2×','V2|vol','V2|body','V2+body3×']
print(f'{"Year":<5} {"N":>4}', end='')
for l in col_lbls: print(f'{l:>12}', end='')
print(); print('-'*95)
for yr, g in s.groupby('year'):
    g = g.reset_index(drop=True)
    d20  = g['brk_dist']  < 0.20
    body = g['body_ratio'] < 0.70
    vol  = g['vol_ratio']  > 1.30
    print(f'{yr:<5} {len(g):>4}', end='')
    for mode in col_modes:
        w = g['r'].copy().astype(float)
        if mode=='V2':      w[d20]*=2.0
        elif mode=='body':  w[body]*=2.0
        elif mode=='vol':   w[vol]*=2.0
        elif mode=='V2|vol':w[d20|vol]*=2.0
        elif mode=='V2|body':w[d20|body]*=2.0
        elif mode=='V2+body3x': w[d20&body]*=3.0; w[d20&~body]*=2.0
        print(f'{w.mean():>+12.3f}', end='')
    print()
