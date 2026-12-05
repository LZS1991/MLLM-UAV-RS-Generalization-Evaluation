# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""重绘 Fig 9：删除 GFM 与 MTP-B 两条旧特征曲线，保留 DINOv3-B/L 与 SelectiveMAE-B-4M"""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import pandas as pd, numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(MANUSCRIPT_DIR)
T = ROOT / "supporting_materials" / "tables"
d = pd.read_csv(T / 'S14b_layer_depth_effect.csv', encoding='utf-8-sig')
print(sorted(d.model_name.unique()))

KEEP = {'DINOv3-ViT-Base-lvd1689m': ('DINOv3-B', '#5fb3e8'),
        'DINOv3-ViT-Large-lvd1689m': ('DINOv3-L', '#1f6fb4'),
        'SelectiveMAE-ViT-Base-4M': ('SelectiveMAE-B-4M', '#e8a200')}
d = d[d.model_name.isin(KEEP)].copy()
g = d.groupby(['model_name', 'stage'])[['pca_r3', 'knn_acc', 'nmi']].mean().reset_index()
g = g.sort_values(['model_name', 'stage'])
g['depth'] = g.groupby('model_name').cumcount() + 1
print(g.groupby('model_name').depth.max())
print(len(g), 'points')

plt.rcParams.update({'font.size': 11, 'axes.titlesize': 11})
# Reset to matplotlib default font family and math font set
plt.rcParams['font.family'] = plt.rcParamsDefault['font.family']
plt.rcParams['mathtext.fontset'] = plt.rcParamsDefault['mathtext.fontset']
fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), dpi=1200)
plots = [('pca_r3', r'(a) Variance concentration ($\bar{R}_3$)', r'$\bar{R}_3$'),
         ('nmi', '(b) Semantic structuring (NMI)', 'NMI'),
         ('knn_acc', '(c) Downstream quality ($k$-NN)', '$k$-NN Top-1')]
for ax, (col, title, ylab) in zip(axes, plots):
    ax.grid(True, ls=':', lw=0.7, color='0.85', zorder=0)
    for mo, (lab, c) in KEEP.items():
        s = g[g.model_name == mo]
        ax.plot(s.depth, s[col], marker='o', ms=5, lw=1.8, color=c, label=lab, zorder=3)
    ax.set_title(title, pad=6)
    ax.set_xlabel('Normalized Depth')
    ax.set_ylabel(ylab)
    ax.set_xticks([1, 2, 3, 4])
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
h = [Line2D([], [], marker='o', ls='-', lw=1.8, ms=5, color=c, label=l) for l, c in KEEP.values()]
fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
out = ROOT / "images" / "Fig_09_Layer_Wise_Evolution.jpg"
save_both(fig, out, dpi=1200, facecolor='white', bbox_inches='tight')
print('saved', out)
