"""Generate MC bands chart for README docs/mc_chart.png"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

ROOT = os.path.join(os.path.dirname(__file__), '..')
with open(os.path.join(ROOT, 'mc_out.json')) as f:
    d = json.load(f)

DARK = '#0d1117'; GRID = '#21262d'; TEXT = '#e6edf3'; SUBTEXT = '#8b949e'
fig, ax = plt.subplots(figsize=(11, 5), facecolor=DARK)
ax.set_facecolor(DARK)

for arm in d['arms']:
    c = arm['color']
    nyr = arm['nyr']
    n = arm['n_steps']
    xs = np.linspace(0, d['fwd_yrs'], n)
    b = arm['bands']
    p5  = np.array(b['5'])
    p25 = np.array(b['25'])
    p50 = np.array(b['50'])
    p75 = np.array(b['75'])
    p95 = np.array(b['95'])

    ax.fill_between(xs, p5, p95, color=c, alpha=0.08)
    ax.fill_between(xs, p25, p75, color=c, alpha=0.15)
    line, = ax.plot(xs, p50, color=c, lw=2, label=arm['label'])

    # end annotation
    end_val = p50[-1]
    end_pct = (end_val / d['start'] - 1) * 100
    ax.annotate(f"  ${end_val/1e3:.0f}k\n  +{end_pct:.0f}%",
                xy=(xs[-1], end_val), color=c, fontsize=8.5,
                va='center', fontweight='bold')

ax.axhline(d['start'], color=SUBTEXT, lw=0.8, ls='--', alpha=0.5)
ax.text(0.01, d['start'] * 1.04, '$25k start', color=SUBTEXT, fontsize=8,
        transform=ax.get_yaxis_transform())

ax.set_xlabel('Years forward', color=SUBTEXT, fontsize=9)
ax.set_ylabel('Account value (USD)', color=SUBTEXT, fontsize=9)
ax.tick_params(colors=SUBTEXT, labelsize=8)
for sp in ax.spines.values(): sp.set_edgecolor(GRID)
ax.yaxis.set_major_formatter(lambda x, _: f'${x/1e3:.0f}k')
ax.grid(color=GRID, lw=0.5)
ax.set_xlim(0, d['fwd_yrs'])

legend_handles = [
    mpatches.Patch(facecolor='none', edgecolor=a['color'], label=a['label'] + f"  p50=${a['finals']['p50']/1e3:.0f}k")
    for a in d['arms']
]
legend_handles.append(mpatches.Patch(facecolor='none', edgecolor=SUBTEXT, linestyle='--',
                                      label='Shaded: 5–95th pct'))
ax.legend(handles=legend_handles, fontsize=8, framealpha=0.15,
          facecolor='#161b22', edgecolor=GRID, labelcolor=TEXT,
          loc='upper left')

ax.set_title(f"Monte Carlo — {d['n_paths']:,} bootstrap paths, {d['fwd_yrs']}yr forward, $25k start, 1% base risk",
             color=TEXT, fontsize=10, pad=10)

plt.tight_layout()
out = os.path.join(ROOT, 'docs', 'mc_chart.png')
plt.savefig(out, dpi=150, facecolor=DARK, bbox_inches='tight')
print(f'Saved: {os.path.abspath(out)}')
