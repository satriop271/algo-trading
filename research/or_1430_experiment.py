"""
Experiment: use the 14:30 bar as OR instead of the 14:00 bar.
  Current:  OR=14:00 bar, breakout check=14:30 bar, entry=15:00 open
  New:      OR=14:30 bar, breakout check=15:00 bar, entry=15:30 open

Only CLOSEBREAK-VOLFILT logic — compare apples to apples.
"""
import sys, io, contextlib, re
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
import numpy as np
from orb.core import load_mt5_data, detect_session_hour, analyze
from orb.configs import CLOSEBREAK_VOLFILT_M30

def build_1430_or(df, cfg):
    """Identical to CLOSEBREAK-VOLFILT logic but OR = 14:30 bar (iloc[1] of session)."""
    min_sb     = cfg["min_session_bars"]
    min_rod    = cfg["min_rest_of_day"]
    be_r       = cfg.get("breakeven_trigger_r", 1.0)
    trail_r    = cfg.get("trail_r", 1.0)
    trail_r_tight  = cfg.get("trail_r_tight", None)
    trail_switch_r = cfg.get("trail_switch_r", 3.0)
    min_or_body_ratio = cfg.get("min_or_body_ratio", None)
    frac       = cfg.get("close_break_stop_fraction", 0.35)
    vol_thresh = cfg.get("vol_filter_threshold", 2.0)
    vol_window = cfg.get("vol_filter_window", 20)

    df = df.copy()
    df["_hour"] = df.index.hour
    df["_date"] = df.index.date

    # vol filter: still based on the 14:00 bar volume (same macro-event filter)
    _or_vol = df[df.index.hour == 14]["volume"].groupby(df[df.index.hour == 14].index.date).first()
    _or_vol.index = pd.to_datetime(_or_vol.index)
    _vol_median = _or_vol.rolling(vol_window).median().shift(1)
    _vol_ratio  = (_or_vol / _vol_median).to_dict()

    session_open_hour = detect_session_hour(df)
    records = []

    for day, day_df in df.groupby("_date"):
        day_df  = day_df.sort_index()
        session = day_df[day_df["_hour"] >= session_open_hour]
        # need at least 2 bars before OR (14:00 + 14:30), then rest
        if len(session) < min_sb + 1:
            continue

        # vol filter on the 14:00 bar (same as original)
        day_ts = pd.Timestamp(day)
        ratio  = _vol_ratio.get(day_ts, np.nan)
        if pd.isna(ratio) or ratio >= vol_thresh:
            continue

        # OR = 14:30 bar (index 1 of session)
        or_bar   = session.iloc[1]
        or_open  = or_bar["open"]
        or_close = or_bar["close"]
        or_high  = or_bar["high"]
        or_low   = or_bar["low"]
        or_range = or_high - or_low
        if or_range == 0:
            continue

        # body ratio filter on the 14:30 bar
        if min_or_body_ratio is not None:
            or_body = abs(or_close - or_open)
            if or_body / or_range < min_or_body_ratio:
                continue

        # rest = bars from 15:00 onwards
        rest  = session.iloc[2:]
        if len(rest) < min_rod:
            continue

        # breakout window = 1 bar (15:00 bar must close outside OR)
        watch_bar = rest.iloc[0]
        if watch_bar["close"] > or_high:
            breakout_side = 1
        elif watch_bar["close"] < or_low:
            breakout_side = -1
        else:
            continue

        # entry bar = 15:30 bar
        if len(rest) < 2:
            continue
        entry_bar    = rest.iloc[1]
        outcome_bars = rest.iloc[2:]

        side = breakout_side
        initial_stop = (or_low + frac*or_range) if side==1 else (or_high - frac*or_range)
        entry     = entry_bar["open"]
        stop_dist = abs(entry - initial_stop)
        if stop_dist == 0 or (side==1 and initial_stop>=entry) or (side==-1 and initial_stop<=entry):
            continue

        current_stop = initial_stop
        be_triggered = False
        peak_price   = entry
        exit_price   = outcome_bars.iloc[-1]["close"] if len(outcome_bars) else entry_bar["close"]

        stopped_on_entry = False
        if side==1 and entry_bar["low"] <= current_stop:
            exit_price = current_stop; stopped_on_entry = True
        elif side==-1 and entry_bar["high"] >= current_stop:
            exit_price = current_stop; stopped_on_entry = True

        for _, bar in outcome_bars.iterrows():
            if stopped_on_entry: break
            if side==1 and bar["low"] <= current_stop:   exit_price = current_stop; break
            elif side==-1 and bar["high"] >= current_stop: exit_price = current_stop; break
            if not be_triggered:
                if side==1 and bar["high"] >= entry + be_r*stop_dist:   be_triggered=True; peak_price=bar["high"]
                elif side==-1 and bar["low"] <= entry - be_r*stop_dist: be_triggered=True; peak_price=bar["low"]
            if be_triggered:
                profit_r = side*(peak_price-entry)/stop_dist
                eff = trail_r_tight if (trail_r_tight and profit_r >= trail_switch_r) else trail_r
                trail_dist = eff*stop_dist
                if side==1:   peak_price=max(peak_price,bar["high"]); current_stop=max(current_stop,peak_price-trail_dist)
                else:         peak_price=min(peak_price,bar["low"]);  current_stop=min(current_stop,peak_price+trail_dist)

        records.append({
            "date": day, "side": side, "entry": entry, "stop_dist": stop_dist,
            "or_range": or_range, "weekday": day_ts.weekday(),
            "exit_price": exit_price, "breakeven_triggered": be_triggered,
            "mae_r": 0.0, "mfe_r": 0.0,
        })

    return pd.DataFrame(records)


cfg = {**CLOSEBREAK_VOLFILT_M30, 'start_date': None}
df, sc = load_mt5_data('USTEC', 'M30', None)

# ── run both ──────────────────────────────────────────────────────────────────
from orb.core import build_setups

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    s_orig = build_setups(df, cfg)
    analyze(s_orig, df, sc, label='CLOSEBREAK-VOLFILT (OR=14:00)', cfg=cfg)
out_orig = buf.getvalue()

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    s_new = build_1430_or(df, cfg)
    analyze(s_new, df, sc, label='CLOSEBREAK-VOLFILT (OR=14:30)', cfg=cfg)
out_new = buf.getvalue()

def parse(out):
    r = {}
    for line in out.split('\n'):
        if 'Full-period' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%.*Trades=(\d+)', line)
            if m: r.update({'cagr':float(m.group(1)),'sharpe':float(m.group(2)),'mdd':float(m.group(3)),'n':int(m.group(4))})
        if 'Walk-forward OOS' in line:
            m = re.search(r'CAGR=([\d.-]+)%.*Sharpe=([\d.-]+).*MaxDD=(-[\d.]+)%', line)
            if m: r.update({'oos_sharpe':float(m.group(2)),'oos_mdd':float(m.group(3))})
        if 'Beat' in line:
            m = re.search(r'Beat ([\d.]+)%', line)
            if m: r['rand'] = float(m.group(1))
        if 'WARNING' in line: r['frag'] = 'fragile'
        if 'Concentration check passed' in line: r['frag'] = 'ok'
    return r

def stats(s):
    s = s.copy()
    s['r'] = s['side'] * (s['exit_price'] - s['entry']) / s['stop_dist']
    s['year'] = s['date'].apply(lambda d: d.year)
    mcl = 0; cur = 0
    for v in s['r']:
        cur = cur+1 if v < 0 else 0
        mcl = max(mcl, cur)
    return {
        'n':   len(s),
        'nyr': s.groupby('year').size().mean(),
        'wr':  100*(s['r']>0).mean(),
        'exp': s['r'].mean(),
        'tot': s['r'].sum(),
        'maxw': s['r'].max(),
        'mcl': mcl,
        's': s,
    }

r_orig = {**parse(out_orig), **stats(s_orig)}
r_new  = {**parse(out_new),  **stats(s_new)}

# ── summary ───────────────────────────────────────────────────────────────────
print()
W = 28
print(f'  {"Metric":<18}  {"OR=14:00 (current)":>{W}}  {"OR=14:30 (new)":>{W}}')
print('  ' + '-'*72)
for hdr, k, fmt in [
    ('N total',    'n',         '.0f'),
    ('N/year',     'nyr',       '.1f'),
    ('Win%',       'wr',        '.1f'),
    ('Exp R',      'exp',       '+.3f'),
    ('Total R',    'tot',       '+.1f'),
    ('Max win',    'maxw',      '+.3f'),
    ('MCL',        'mcl',       '.0f'),
    ('Sharpe',     'sharpe',    '.2f'),
    ('OOS Sharpe', 'oos_sharpe','.2f'),
    ('MaxDD%',     'mdd',       '.1f'),
    ('Rand%',      'rand',      '.1f'),
    ('Conc',       'frag',      's'),
]:
    vo = r_orig.get(k, '-'); vn = r_new.get(k, '-')
    co = str(vo) if fmt=='s' or vo=='-' else format(vo, fmt)
    cn = str(vn) if fmt=='s' or vn=='-' else format(vn, fmt)
    print(f'  {hdr:<18}  {co:>{W}}  {cn:>{W}}')

# ── year-by-year ──────────────────────────────────────────────────────────────
print()
print(f'  {"Year":<6}  {"OR=14:00":>20}  {"OR=14:30":>20}')
print('  ' + '-'*52)
so = r_orig['s']; sn = r_new['s']
so['year'] = so['date'].apply(lambda d: d.year)
sn['year'] = sn['date'].apply(lambda d: d.year)
for yr in sorted(so['year'].unique()):
    go = so[so['year']==yr]; gn = sn[sn['year']==yr]
    co = f'{go["r"].mean():+.3f}R / {len(go)}' if len(go) else '-'
    cn = f'{gn["r"].mean():+.3f}R / {len(gn)}' if len(gn) else '-'
    print(f'  {yr:<6}  {co:>20}  {cn:>20}')
