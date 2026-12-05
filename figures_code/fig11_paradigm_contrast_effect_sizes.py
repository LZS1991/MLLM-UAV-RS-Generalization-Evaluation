# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Redraw Fig. 12: paradigm contrast effect sizes with family-block confidence intervals."""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import json, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Reset to matplotlib default font family and math font set
plt.rcParams['font.family'] = plt.rcParamsDefault['font.family']
plt.rcParams['mathtext.fontset'] = plt.rcParamsDefault['mathtext.fontset']

ROOT = Path(MANUSCRIPT_DIR)
ARCH = ROOT / "_archive_20261129" / "02_历史快照与旧流程" / "_archive_process_20261123" / "revisions" / "_rev20261117"
E = json.load(open(ARCH / "out_effect_sizes.json", encoding='utf-8'))
rows = []
LAB = {'SS-Disc': 'SS-Disc', 'MIM': 'MIM', 'Supervised': 'Sup'}
MET = {'r1': r'$\bar{R}_1$', 'R3': r'$\bar{R}_3$', 'H_var': r'$\bar{H}_{\mathrm{var}}$', 'R_mean': r'$\bar{R}_{\mathrm{mean}}$'}
for pa, pb, mk, na, nb, ma, mb, d, lo, hi in E['family']:
    if (pa, pb) == ('SS-Disc', 'MIM'):
        pair = 'SS-Disc vs. MIM'; dd, l, h = float(d), float(lo), float(hi)
    else:
        pair = f'{LAB[pb]} vs. {LAB[pa]}'
        dd, l, h = -float(d), -float(hi), -float(lo)
    rows.append((mk, pair, dd, l, h))

ORDER_P = ['Sup vs. SS-Disc', 'Sup vs. MIM', 'SS-Disc vs. MIM']
COL = {'Sup vs. SS-Disc': '#1f6fb4', 'Sup vs. MIM': '#e8a200', 'SS-Disc vs. MIM': '#1b9e77'}
ORDER_M = ['r1', 'R3', 'H_var', 'R_mean']

fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=1200)
ax.grid(True, axis='x', ls=':', lw=0.7, color='0.85', zorder=0)
ax.axvspan(-0.2, 0.2, color='0.90', zorder=1)
ax.axvline(0, color='0.25', lw=1.0, zorder=2)
y = 0; yticks = []; ylabels = []
for mk in ORDER_M:
    for pair in ORDER_P:
        r = [x for x in rows if x[0] == mk and x[1] == pair][0]
        ax.errorbar(r[2], y, xerr=[[r[2]-r[3]], [r[4]-r[2]]], fmt='o', ms=6, lw=1.4,
                    color=COL[pair], capsize=3, zorder=4)
        yticks.append(y); ylabels.append(MET[mk]); y += 1
    y += 0.35
ax.set_yticks(yticks); ax.set_yticklabels(ylabels)
ax.invert_yaxis()
ax.set_xlabel("Cohen's $d$ (family-block bootstrap, 95% CI)")
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)
h = [Line2D([], [], marker='o', ls='-', lw=1.4, ms=6, color=c, label=p) for p, c in COL.items()]
ax.legend(handles=h, loc='upper right', fontsize=9, frameon=True)
ax.set_xlim(-3.2, 3.2)
fig.tight_layout()
save_both(fig, ROOT / "images" / "Fig_12_Paradigm_Contrast_Effect_Sizes.jpg", dpi=1200, facecolor='white')
print('saved')
for r in rows: print(r[0], r[1], f'{r[2]:+.3f} [{r[3]:+.3f},{r[4]:+.3f}]')
