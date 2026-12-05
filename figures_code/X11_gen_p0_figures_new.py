# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regenerate fig_mediation_path.png (v3 - publication-quality layout).

Design language:
  - 3-column flow: Paradigm -> candidate metrics -> Downstream.
  - Orthogonal (elbow) connectors so no two arrows overlap.
  - Non-significant a-path: dashed grey-red with an explicit "n.s." tag.
  - Significant a-paths: solid blue (SS-Disc) / orange (MIM), curved to their own boxes.
  - b-path: solid green, thicker.
  - Clean panel with consistent fonts, spacing and a subtle note box.
"""
from result_saver import save_both
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

fig, ax = plt.subplots(figsize=(13.2, 6.4), dpi=300)
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 6.4)
ax.axis('off')

# ------------------------------------------------------------------
#  Palette (muted, print-friendly)
# ------------------------------------------------------------------
C_BLUE   = '#1F77B4'
C_ORANGE = '#D97706'
C_GREEN  = '#2E8B57'
C_RED    = '#C0392B'
C_GREY   = '#5D6D7E'
C_LINE   = '#85929E'
NODE_EC  = '#34495E'

def node(x, y, w, h, text, ec=NODE_EC, fc='white', fs=13, bold=False,
         lw=1.6, tc='#1B2631', rounded=0.14, ls='-'):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle=f'round,pad=0.02,rounding_size={rounded}',
                       fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=3)
    ax.add_patch(p)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', color=tc,
            linespacing=1.5, zorder=4)

def elbow(x1, y1, x2, y2, color, lw=1.8, style='-', rad=0.0, zorder=2):
    """Curved/elbow connector with arrowhead."""
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f'arc3,rad={rad}',
                        arrowstyle='-|>', mutation_scale=16,
                        color=color, lw=lw, linestyle=style,
                        shrinkA=4, shrinkB=4, zorder=zorder)
    ax.add_patch(a)

def elabel(x, y, text, color, fs=10, ha='center', va='center', bold=False, zorder=5):
    ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color,
            fontweight='bold' if bold else 'normal', linespacing=1.4, zorder=zorder)

# ==================================================================
#  Column 1 : Paradigm
# ==================================================================
node(0.30, 2.10, 2.30, 2.60, 'Paradigm\n\n$SS\\text{-}Disc$\n$MIM$',
     ec=C_BLUE, fs=14, bold=True, lw=2.2)
# paradigm-side anchor points (right edge)
y_ss = 3.55   # SS-Disc row
y_mim = 3.00  # MIM row

# ==================================================================
#  Column 2 : candidate metrics
# ==================================================================
# R3 (top)
node(4.55, 4.05, 2.75, 1.30, r'Candidate mediator $\bar{R}_3$',
     ec=C_RED, fs=14, bold=True, lw=2.0)
# H_var / R_mean (bottom row, two boxes side by side)
node(4.55, 2.05, 2.75, 1.05, r'$H_{\mathrm{var}}$', ec=C_BLUE, fs=13, bold=True)
node(4.55, 0.55, 2.75, 1.05, r'$R_{\mathrm{mean}}$', ec=C_ORANGE, fs=13, bold=True)

# ==================================================================
#  Column 3 : Downstream
# ==================================================================
node(9.85, 2.80, 2.95, 1.70, 'Downstream\n\n$k$-NN Top-1',
     ec=C_GREEN, fs=14, bold=True, lw=2.2)

# ==================================================================
#  Arrows
# ==================================================================
# a-path: Paradigm -> R3  (single dashed arrow, both paradigm values)
elbow(2.62, 4.25, 4.50, 4.55, C_RED, lw=1.8, style=(0, (5, 3)), rad=-0.10)
elabel(3.50, 4.95,
       r'$a=-0.075\ (SS\text{-}Disc)$' + '\n' + r'$a=-0.012\ (MIM)$',
       C_RED, fs=10.5)

# significant a-paths: Paradigm -> H_var / R_mean
elbow(2.62, 3.42, 4.50, 2.45, C_BLUE, lw=2.0, rad=-0.15)
elabel(3.55, 3.12, r'$a=+0.345$', C_BLUE, fs=10.5)
elbow(2.62, 2.60, 4.50, 1.05, C_ORANGE, lw=2.0, rad=0.18)
elabel(3.50, 1.72, r'$a=-2.144$', C_ORANGE, fs=10.5)

# b-path: R3 -> k-NN
elbow(7.35, 4.45, 9.80, 3.85, C_GREEN, lw=2.6, rad=-0.05)
elabel(8.55, 4.85, r'$b=-115.2\ (p<0.001)$', C_GREEN, fs=11.5, bold=True)

# ==================================================================
#  Significance tags on the paradigm side
# ==================================================================
elabel(1.45, 4.95, 'n.s.', C_RED, fs=10, ha='center', bold=True)

# ==================================================================
#  Annotation / note box
# ==================================================================
note = (r'$\bar{R}_3$ is not confirmed as a mediator: the paradigm-to-$\bar{R}_3$ ($a$) '
        r'path is not significant, while the $\bar{R}_3\to k$-NN ($b$) path is. '
        r'Only $SS\text{-}Disc\to H_{\mathrm{var}}$ and $MIM\to R_{\mathrm{mean}}$ '
        r'a-paths reach significance (SM S31).')
# wrap manually into ~3 balanced lines
note_lines = [
    r'$\bar{R}_3$ is not confirmed as a mediator: the paradigm-to-$\bar{R}_3$ ($a$) path is not significant,',
    r'while the $\bar{R}_3 \to k$-NN ($b$) path is significant. Only $SS\text{-}Disc\to H_{\mathrm{var}}$ and',
    r'$MIM\to R_{\mathrm{mean}}$ a-paths reach significance (SM S31).',
]
p = FancyBboxPatch((0.30, 0.06), 12.50, 0.95,
                   boxstyle='round,pad=0.02,rounding_size=0.10',
                   fc='#FDF2E9', ec=C_RED, lw=1.2, zorder=3)
ax.add_patch(p)
ax.text(6.55, 0.535, '\n'.join(note_lines), ha='center', va='center', fontsize=9.6,
        color='#6E2C00', linespacing=1.55, zorder=4)

# ==================================================================
#  Title
# ==================================================================
ax.text(6.6, 6.12, 'Association decomposition of the paradigm-to-downstream relationship',
        ha='center', va='center', fontsize=15, fontweight='bold', color='#1B2631')

save_both(plt, 'result/fig_mediation_path.png', dpi=300, bbox_inches='tight',
            facecolor='white', pad_inches=0.08)
print('saved images/fig_mediation_path.png')
