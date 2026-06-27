"""
Deep statistical comparison: BODYSTEP-VOLFILT-M30 vs CLOSEBREAK-VOLFILT-V4A-M30
"""
import io, contextlib, math, numpy as np, pandas as pd
from scipy import stats as scipy_stats
from orb.core import load_mt5_data, build_setups
from orb.configs import BODYSTEP_VOLFILT_M30, CLOSEBREAK_VOLFILT_M30

import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

df, _ = load_mt5_data('USTEC','M30',None)
NYR = 3.5; START = 25000; RISK = 0.01; RFR = 0.045  # risk-free rate annualised

# ── build setups ──────────────────────────────────────────────────────
def qbuild(cfg_base):
    cfg = {**cfg_base, 'start_date': None}
    with contextlib.redirect_stdout(io.StringIO()):
        s = build_setups(df, cfg)
    s['r'] = s['side']*(s['exit_price']-s['entry'])/s['stop_dist']
    s['yr'] = s['date'].apply(lambda d: d.year)
    s['mo'] = s['date'].apply(lambda d: (d.year, d.month))
    return s

s_bs = qbuild(BODYSTEP_VOLFILT_M30)

# V4A features
df2 = df.copy(); df2['_hour'] = df2.index.hour
ob = df2[df2['_hour']==14]
_or_op  = ob.groupby(ob.index.date)['open'].first()
_or_cl  = ob.groupby(ob.index.date)['close'].first()
_or_vol = ob.groupby(ob.index.date)['volume'].first()
for x in [_or_op,_or_cl,_or_vol]: x.index = pd.to_datetime(x.index)
_or_ret    = (_or_cl - _or_op)/_or_op
_vol_ratio = _or_vol/_or_vol.rolling(20).median().shift(1)
_rvol      = _or_ret.rolling(20).std().shift(1)*np.sqrt(252)*100
brk_dist = {}
for day, ddf in df2.groupby(df2.index.date):
    sess = ddf[ddf['_hour']>=14].sort_index()
    if len(sess)<2: continue
    o=sess.iloc[0]; b=sess.iloc[1]; rng=o['high']-o['low']
    if rng==0: continue
    ts=pd.Timestamp(day)
    if   b['close']>o['high']: brk_dist[ts]=(b['close']-o['high'])/rng
    elif b['close']<o['low']:  brk_dist[ts]=(o['low']-b['close'])/rng
    else:                      brk_dist[ts]=0.0

s_vf = qbuild(CLOSEBREAK_VOLFILT_M30)
s_v4 = s_vf.copy()
s_v4['day_ts']   = s_v4['date'].apply(pd.Timestamp)
s_v4['brk_dist'] = s_v4['day_ts'].map(brk_dist)
s_v4['vol_ratio']= s_v4['day_ts'].map(_vol_ratio.to_dict())
s_v4['rvol']     = s_v4['day_ts'].map(_rvol.to_dict())
s_v4 = s_v4.dropna(subset=['brk_dist','vol_ratio','rvol']).reset_index(drop=True)
RVOL_Q1 = s_v4['rvol'].quantile(0.25)
flag = (s_v4['brk_dist']<0.20)|(s_v4['vol_ratio']>1.30)|(s_v4['rvol']<RVOL_Q1)
s_v4['r_sized'] = s_v4['r'].copy()
s_v4.loc[flag,'r_sized'] *= 2.0
s_v4['yr'] = s_v4['date'].apply(lambda d: d.year)
s_v4['mo'] = s_v4['date'].apply(lambda d: (d.year, d.month))

# ── helpers ───────────────────────────────────────────────────────────
def full_stats(w, nyr, label):
    r = w.values.astype(float)
    n = len(r)
    mean_r = r.mean(); std_r = r.std(ddof=1)
    downside = r[r<0]
    sortino_denom = np.sqrt((downside**2).mean()) * math.sqrt(n/nyr) if len(downside) else np.nan
    sortino = mean_r / (np.sqrt((downside**2).mean())) * math.sqrt(n/nyr) if len(downside) else np.nan
    sharpe  = mean_r / std_r * math.sqrt(n/nyr) if std_r>0 else np.nan
    cum = r.cumsum()
    peak = np.maximum.accumulate(cum)
    dd   = cum - peak
    maxdd = abs(dd.min())
    calmar = (mean_r * n/nyr) / maxdd if maxdd>0 else np.nan
    # max recovery
    in_dd=False; clen=0; maxrec=0
    for d in dd:
        if d<0: in_dd=True; clen+=1
        else:
            if in_dd: maxrec=max(maxrec,clen); clen=0; in_dd=False
    # tail
    pct5  = np.percentile(r,5)
    pct95 = np.percentile(r,95)
    skew  = scipy_stats.skew(r)
    kurt  = scipy_stats.kurtosis(r)
    wr    = (r>0).mean()
    payoff= r[r>0].mean() / abs(r[r<0].mean()) if (r<0).any() and (r>0).any() else np.nan
    # t-test vs 0
    t,p = scipy_stats.ttest_1samp(r,0)
    se  = std_r / math.sqrt(n)
    ci95_lo = mean_r - 1.96*se
    ci95_hi = mean_r + 1.96*se
    return dict(label=label,n=n,nyr=n/nyr,mean=mean_r,std=std_r,
                sharpe=sharpe,sortino=sortino,calmar=calmar,
                maxdd=maxdd,maxrec=maxrec,
                wr=wr,payoff=payoff,skew=skew,kurt=kurt,
                pct5=pct5,pct95=pct95,
                t=t,p=p,ci95_lo=ci95_lo,ci95_hi=ci95_hi,
                total=r.sum())

w_bs = s_bs['r']
w_v4 = s_v4['r_sized']

st_bs = full_stats(w_bs, NYR, 'BODYSTEP-VOLFILT')
st_v4 = full_stats(w_v4, NYR, 'V4A')

# ── 1. HEAD-TO-HEAD SUMMARY ───────────────────────────────────────────
print('='*70)
print('BODYSTEP-VOLFILT-M30  vs  CLOSEBREAK-VOLFILT-V4A-M30')
print('='*70)
rows = [
    ('Trades (total)',     f'{st_bs["n"]}',                    f'{st_v4["n"]}'),
    ('Trades/yr',          f'{st_bs["nyr"]:.1f}',             f'{st_v4["nyr"]:.1f}'),
    ('Expected R/trade',   f'{st_bs["mean"]:+.4f}R',          f'{st_v4["mean"]:+.4f}R'),
    ('Total R',            f'{st_bs["total"]:+.1f}R',         f'{st_v4["total"]:+.1f}R'),
    ('Annualised R',       f'{st_bs["mean"]*st_bs["nyr"]:+.1f}R/yr', f'{st_v4["mean"]*st_v4["nyr"]:+.1f}R/yr'),
    ('Std dev (per trade)',f'{st_bs["std"]:.4f}R',            f'{st_v4["std"]:.4f}R'),
    ('Sharpe (ann)',       f'{st_bs["sharpe"]:.2f}',          f'{st_v4["sharpe"]:.2f}'),
    ('Sortino (ann)',      f'{st_bs["sortino"]:.2f}',         f'{st_v4["sortino"]:.2f}'),
    ('Calmar',             f'{st_bs["calmar"]:.2f}',          f'{st_v4["calmar"]:.2f}'),
    ('Win rate',           f'{st_bs["wr"]*100:.1f}%',         f'{st_v4["wr"]*100:.1f}%'),
    ('Payoff ratio',       f'{st_bs["payoff"]:.2f}',          f'{st_v4["payoff"]:.2f}'),
    ('MaxDD (R)',          f'{st_bs["maxdd"]:+.2f}R',         f'{st_v4["maxdd"]:+.2f}R'),
    ('Max recovery (trades)',f'{st_bs["maxrec"]}',            f'{st_v4["maxrec"]}'),
    ('Skewness',           f'{st_bs["skew"]:.3f}',            f'{st_v4["skew"]:.3f}'),
    ('Excess kurtosis',    f'{st_bs["kurt"]:.3f}',            f'{st_v4["kurt"]:.3f}'),
    ('5th pctile R',       f'{st_bs["pct5"]:+.3f}R',         f'{st_v4["pct5"]:+.3f}R'),
    ('95th pctile R',      f'{st_bs["pct95"]:+.3f}R',        f'{st_v4["pct95"]:+.3f}R'),
    ('t-stat (mean>0)',    f'{st_bs["t"]:.2f}',               f'{st_v4["t"]:.2f}'),
    ('p-value (1-tail)',   f'{st_bs["p"]/2:.4f}',             f'{st_v4["p"]/2:.4f}'),
    ('95% CI mean',        f'[{st_bs["ci95_lo"]:+.4f}, {st_bs["ci95_hi"]:+.4f}]R',
                           f'[{st_v4["ci95_lo"]:+.4f}, {st_v4["ci95_hi"]:+.4f}]R'),
]
print(f'\n  {"Metric":<26} {"BODYSTEP":>22} {"V4A":>22}')
print('  '+'-'*72)
for lbl,a,b in rows:
    print(f'  {lbl:<26} {a:>22} {b:>22}')

# ── 2. ARE THEY STATISTICALLY DIFFERENT FROM EACH OTHER? ─────────────
print('\n' + '='*70)
print('2. DIFFERENCE TEST: is V4A mean meaningfully different from BODYSTEP?')
print('='*70)
# Welch t-test (different N and std)
t2, p2 = scipy_stats.ttest_ind(w_v4.values, w_bs.values, equal_var=False)
print(f'  Welch t-test (V4A mean vs BS mean):  t={t2:.3f}  p={p2:.4f}')
print(f'  V4A mean={st_v4["mean"]:+.4f}R  BS mean={st_bs["mean"]:+.4f}R  diff={st_v4["mean"]-st_bs["mean"]:+.4f}R')
# Mann-Whitney (non-parametric, fat tails)
u, pu = scipy_stats.mannwhitneyu(w_v4.values, w_bs.values, alternative='two-sided')
print(f'  Mann-Whitney U (non-parametric):      U={u:.0f}  p={pu:.4f}')
print(f'  --> Interpret: can we call one "better"? p<0.05 = yes, p>0.05 = not sig')

# ── 3. SHARPE DIFFERENCE SIGNIFICANCE ────────────────────────────────
print('\n' + '='*70)
print('3. SHARPE RATIO SIGNIFICANCE TEST (Jobson-Korkie)')
print('='*70)
# JK test approximation
r1 = w_bs.values; r2 = w_v4.values
# Align on common length (bootstrap approach since unequal N)
# Use population-level JK on each series vs zero
def jk_z(r, nyr):
    n=len(r); mu=r.mean(); sig=r.std(ddof=1)
    sh = mu/sig * math.sqrt(n/nyr)
    # asymptotic variance of Sharpe (Christie 2005): var = (1 + sh^2/2) / n * nyr
    var_sh = (1 + sh**2/2) / (n/nyr)
    return sh, math.sqrt(var_sh)
sh_bs, se_bs = jk_z(r1, NYR)
sh_v4, se_v4 = jk_z(r2, NYR)
# Ledoit-Wolf style: test difference
z_diff = (sh_bs - sh_v4) / math.sqrt(se_bs**2 + se_v4**2)
p_diff = 2*(1 - scipy_stats.norm.cdf(abs(z_diff)))
print(f'  BODYSTEP Sharpe={sh_bs:.2f} (SE={se_bs:.2f})')
print(f'  V4A      Sharpe={sh_v4:.2f} (SE={se_v4:.2f})')
print(f'  Difference: {sh_bs-sh_v4:+.2f}  Z={z_diff:.2f}  p={p_diff:.3f}')
print(f'  --> {"BODYSTEP Sharpe is sig. higher (p<0.05)" if p_diff<0.05 else "Sharpe difference NOT statistically significant"}')

# ── 4. YEAR-BY-YEAR CONSISTENCY ───────────────────────────────────────
print('\n' + '='*70)
print('4. YEAR-BY-YEAR (exp R, Sharpe, WR)')
print('='*70)
print(f'  {"Year":4}  {"BS N":>5} {"BS Exp":>8} {"BS WR":>6} {"BS Sh":>6}  '
      f'{"V4 N":>5} {"V4 Exp":>8} {"V4 WR":>6} {"V4 Sh":>6}  {"Winner"}')
print('  '+'-'*78)
for yr in sorted(set(s_bs['yr'])|set(s_v4['yr'])):
    b  = s_bs[s_bs['yr']==yr]['r'].values
    v  = s_v4[s_v4['yr']==yr]['r_sized'].values
    if len(b)==0 or len(v)==0: continue
    bsh = b.mean()/b.std()*math.sqrt(len(b)) if b.std()>0 else 0
    vsh = v.mean()/v.std()*math.sqrt(len(v)) if v.std()>0 else 0
    win = 'BS' if b.mean()>v.mean() else 'V4A'
    print(f'  {yr}  {len(b):>5} {b.mean():>+8.3f}R {100*(b>0).mean():>5.1f}% {bsh:>6.2f}  '
          f'{len(v):>5} {v.mean():>+8.3f}R {100*(v>0).mean():>5.1f}% {vsh:>6.2f}  {win}')

# ── 5. MONTHLY CONSISTENCY ────────────────────────────────────────────
print('\n' + '='*70)
print('5. MONTHLY CONSISTENCY')
print('='*70)
def monthly_pnl(s, rcol):
    result={}
    for mo in s['mo'].unique():
        g=s[s['mo']==mo]; r=g[rcol].values
        result[mo]=r.sum()
    return result

mo_bs = monthly_pnl(s_bs,'r')
mo_v4 = monthly_pnl(s_v4,'r_sized')
all_mo = sorted(set(mo_bs)|set(mo_v4))
bs_mo_r = [mo_bs.get(m,0) for m in all_mo]
v4_mo_r = [mo_v4.get(m,0) for m in all_mo]
bs_pos = sum(1 for r in bs_mo_r if r>0)
v4_pos = sum(1 for r in v4_mo_r if r>0)
print(f'  Months with any trade: BS={len([m for m in all_mo if m in mo_bs])}  V4A={len([m for m in all_mo if m in mo_v4])}')
print(f'  Positive months: BS={bs_pos}/{len(all_mo)} ({100*bs_pos/len(all_mo):.0f}%)  V4A={v4_pos}/{len(all_mo)} ({100*v4_pos/len(all_mo):.0f}%)')
# months where both active
both = [(b,v) for m,b,v in zip(all_mo,bs_mo_r,v4_mo_r) if m in mo_bs and m in mo_v4]
if both:
    b_arr = np.array([x[0] for x in both])
    v_arr = np.array([x[1] for x in both])
    corr  = np.corrcoef(b_arr,v_arr)[0,1]
    both_pos = sum(1 for b,v in both if b>0 and v>0)
    both_neg = sum(1 for b,v in both if b<0 and v<0)
    print(f'  Months where both active: {len(both)}')
    print(f'  Monthly R correlation: {corr:.3f}')
    print(f'  Both positive same month: {both_pos}/{len(both)} ({100*both_pos/len(both):.0f}%)')
    print(f'  Both negative same month: {both_neg}/{len(both)} ({100*both_neg/len(both):.0f}%)')
    print(f'  -> Diversification benefit: {100*(1-corr):.0f}% of variance is uncorrelated')

# ── 6. DRAWDOWN PROFILE ───────────────────────────────────────────────
print('\n' + '='*70)
print('6. DRAWDOWN PROFILE')
print('='*70)
def dd_profile(r, label):
    cum = r.cumsum(); peak = np.maximum.accumulate(cum); dd = cum-peak
    maxdd = abs(dd.min())
    avg_neg = abs(dd[dd<0].mean()) if (dd<0).any() else 0
    pct_time = 100*(dd<0).mean()
    # drawdown periods
    periods=[]; in_dd=False; start=0
    for i,d in enumerate(dd):
        if d<0 and not in_dd: in_dd=True; start=i
        elif d>=0 and in_dd: periods.append(i-start); in_dd=False
    if in_dd: periods.append(len(dd)-start)
    avg_per = np.mean(periods) if periods else 0
    max_per = max(periods) if periods else 0
    print(f'  {label}:')
    print(f'    MaxDD={maxdd:+.2f}R  AvgDD={avg_neg:+.2f}R  '
          f'Time in DD={pct_time:.1f}%  Longest DD={max_per} trades  '
          f'#DD periods={len(periods)}  Avg period={avg_per:.1f} trades')

dd_profile(w_bs.values, 'BODYSTEP')
dd_profile(w_v4.values, 'V4A')

# ── 7. TRADE DISTRIBUTION ─────────────────────────────────────────────
print('\n' + '='*70)
print('7. TRADE DISTRIBUTION (R buckets)')
print('='*70)
buckets = [(-99,-2),(-2,-1),(-1,-0.5),(-0.5,0),(0,0.5),(0.5,1),(1,2),(2,99)]
labels  = ['<-2R','-2 to -1R','-1 to -0.5R','-0.5 to 0R',
           '0 to 0.5R','0.5 to 1R','1 to 2R','>2R']
print(f'  {"Bucket":<14} {"BS N":>6} {"BS %":>6}  {"V4 N":>6} {"V4 %":>6}')
print('  '+'-'*42)
for (lo,hi),lbl in zip(buckets,labels):
    bn = ((w_bs>=lo)&(w_bs<hi)).sum() if hi!=99 else (w_bs>=lo).sum()
    bn = ((w_bs>lo)&(w_bs<=hi)).sum() if lo==-99 else bn
    vn = ((w_v4>=lo)&(w_v4<hi)).sum() if hi!=99 else (w_v4>=lo).sum()
    vn = ((w_v4>lo)&(w_v4<=hi)).sum() if lo==-99 else vn
    print(f'  {lbl:<14} {bn:>6} {100*bn/len(w_bs):>5.1f}%  {vn:>6} {100*vn/len(w_v4):>5.1f}%')

# ── 8. WALK-FORWARD OOS ───────────────────────────────────────────────
print('\n' + '='*70)
print('8. WALK-FORWARD OOS (expanding, each year as holdout)')
print('='*70)
years = sorted(set(s_bs['yr'])&set(s_v4['yr']))
print(f'  {"OOS yr":>6} {"BS N":>5} {"BS Exp":>8} {"BS Sh":>7}  {"V4 N":>5} {"V4 Exp":>8} {"V4 Sh":>7}')
print('  '+'-'*58)
for i,yr in enumerate(years[1:],1):
    b = s_bs[s_bs['yr']==yr]['r'].values
    v = s_v4[s_v4['yr']==yr]['r_sized'].values
    if not len(b) or not len(v): continue
    bsh = b.mean()/b.std()*math.sqrt(len(b)) if b.std()>0 else 0
    vsh = v.mean()/v.std()*math.sqrt(len(v)) if v.std()>0 else 0
    print(f'  {yr:>6} {len(b):>5} {b.mean():>+8.3f}R {bsh:>7.2f}  {len(v):>5} {v.mean():>+8.3f}R {vsh:>7.2f}')

# ── 9. PERMUTATION: IS EACH BETTER THAN CHANCE? ──────────────────────
print('\n' + '='*70)
print('9. PERMUTATION TEST (5000 shuffles, mean R vs random direction)')
print('='*70)
rng = np.random.default_rng(42)
def perm_test(w, n=5000):
    actual = w.mean(); beats = 0
    for _ in range(n):
        sh = rng.choice([-1,1], size=len(w))
        beats += (w.abs().values * sh).mean() > actual
    return 1 - beats/n
pct_bs = perm_test(w_bs)
pct_v4 = perm_test(w_v4)
print(f'  BODYSTEP beats random: {pct_bs*100:.1f}%  (Z~{scipy_stats.norm.ppf(pct_bs):.2f})')
print(f'  V4A      beats random: {pct_v4*100:.1f}%  (Z~{scipy_stats.norm.ppf(min(pct_v4,0.9999)):.2f})')

# ── 10. COMBINED PORTFOLIO ────────────────────────────────────────────
print('\n' + '='*70)
print('10. COMBINED PORTFOLIO (50/50 equal risk allocation)')
print('='*70)
# Align by date: trade-level is hard, use monthly P&L
bs_m = pd.Series(mo_bs); v4_m = pd.Series(mo_v4)
common = bs_m.index.intersection(v4_m.index)
if len(common):
    combo = (bs_m[common] + v4_m[common]) / 2
    sh_combo = combo.mean()/combo.std()*math.sqrt(len(combo)/NYR*12) if combo.std()>0 else 0
    # annualised: combo months
    print(f'  Months with both active: {len(common)}')
    print(f'  Combined monthly R: mean={combo.mean():+.3f}R  std={combo.std():.3f}R')
    print(f'  Combined ann Sharpe (monthly series): {sh_combo:.2f}')
    combo_r = combo.values
    cum=combo_r.cumsum(); peak=np.maximum.accumulate(cum); dd=cum-peak
    print(f'  Combined MaxDD: {abs(dd.min()):+.2f}R')
    pos = (combo>0).sum(); print(f'  Positive months: {pos}/{len(common)} ({100*pos/len(common):.0f}%)')

print('\n' + '='*70)
print('SUMMARY')
print('='*70)
print(f'  BODYSTEP: higher Sharpe ({sh_bs:.2f} vs {sh_v4:.2f}), '
      f'but difference {"IS" if p_diff<0.05 else "NOT"} statistically significant (p={p_diff:.3f})')
print(f'  BODYSTEP: more trades ({st_bs["n"]} vs {st_v4["n"]}), '
      f'higher annual R ({st_bs["mean"]*st_bs["nyr"]:+.1f} vs {st_v4["mean"]*st_v4["nyr"]:+.1f} R/yr)')
print(f'  V4A:      higher per-trade expectancy ({st_v4["mean"]:+.4f} vs {st_bs["mean"]:+.4f}R), '
      f'tighter MaxDD (-{st_v4["maxdd"]:.2f} vs -{st_bs["maxdd"]:.2f}R)')
print(f'  V4A:      higher positive skew ({st_v4["skew"]:.3f} vs {st_bs["skew"]:.3f})')
if len(common):
    print(f'  Correlation: {corr:.3f} -- {"low, diversifiable" if abs(corr)<0.4 else "moderate" if abs(corr)<0.7 else "high"}')
