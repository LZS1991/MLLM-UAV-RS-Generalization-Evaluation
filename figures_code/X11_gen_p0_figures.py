# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Fig. 14  Mediation pathway diagram: journal-grade redesign (Nature/TPAMI style).

Redesign notes
--------------
1. Classic mediation triangle: X left, M apex, Y right; the residual direct
   path c' is routed as a curved arc *below* the node row so it can never
   collide with the a/b coefficient labels.
2. Okabe-Ito colour-blind-safe palette retained (blue = mediated paths,
   neutral grey = residual direct path); node fills derived from blue.
3. Typography: Arial/Helvetica 8-9 pt, true minus signs, italic statistics,
   spaced "=" and "p" via mathtext; white halos guarantee legibility.
4. Summary statistics moved into a light inset panel (no free-floating text).
5. Output: 600 dpi PNG + font-embedded vector PDF for submission.
"""
from result_saver import save_both
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

try:                                  # reuse project style when available
    from utils.palette import journal_style
except Exception:                     # standalone fallback
    def journal_style(base_size=9, dpi=600):
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": base_size,
            "pdf.fonttype": 42, "ps.fonttype": 42,   # editable TrueType fonts
            "savefig.dpi": dpi, "figure.dpi": dpi,
        })

# ---- palette (Okabe-Ito, colour-blind safe, grayscale distinguishable) ------
BLUE      = "#0072B2"                 # mediated paths a, b
GREY      = "#888780"                 # residual direct path c'
NODE_FILL = "#E6F0F7"
NODE_EDGE = BLUE
HALO      = dict(fc="white", ec="none", alpha=0.85, pad=1.2)
OUTPUT    = "result"

def fig_mediation():
    journal_style(base_size=9, dpi=600)
    fig, ax = plt.subplots(figsize=(7.0, 3.5))     # TPAMI double-column width
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)

    # ---------------- nodes (rounded boxes) ----------------
    W, H = 2.0, 1.05
    nodes = {"X": ((1.8, 1.1), "Paradigm\n(SS-Disc)"),
             "M": ((4.0, 3.1), "$\\bar{R}_3$\n(mediator)"),
             "Y": ((6.2, 1.1), "${k}$-NN Top-1")}
    for (x, y), t in nodes.values():
        ax.add_patch(FancyBboxPatch((x - W/2, y - H/2), W, H,
                     boxstyle="round,pad=0.02,rounding_size=0.12",
                     fc=NODE_FILL, ec=NODE_EDGE, lw=0.8, zorder=2))
        ax.text(x, y, t, ha="center", va="center", fontsize=9, zorder=3)

    def arrow(p0, p1, color, lw, rad=0.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=11,
                     lw=lw, color=color, shrinkA=2, shrinkB=2,
                     connectionstyle=f"arc3,rad={rad}", zorder=1))

    # ---------------- mediated paths a (X->M) and b (M->Y) ----------------
    arrow((2.0, 1.65), (3.15, 2.55), BLUE, 1.4)
    ax.text(1.40, 2.1, "$a = -0.075$  $(p < 0.001)$",
            ha="center", va="center", fontsize=8, color=BLUE, bbox=HALO)

    arrow((4.85, 2.55), (6.0, 1.65), BLUE, 1.4)
    ax.text(6.60, 2.1, "$b = -115.2$  $(p < 0.001)$",
            ha="center", va="center", fontsize=8, color=BLUE, bbox=HALO)

    # ---------------- residual direct path c' (arc below nodes) -------------
    arrow((2.75, 1.0), (5.20, 1.0), GREY, 1.1, rad=-0.28)
    ax.text(4.0, 1.2, "$c^{\\prime} = 8.56$ (direct)",
            ha="center", va="top", fontsize=8, color=GREY, bbox=HALO)

    # ---------------- summary inset panel ----------------
    ax.add_patch(FancyBboxPatch((0.8, 0.05), 6.4, 0.36,
                 boxstyle="round,pad=0.02,rounding_size=0.12",
                 fc="#F5F5F4", ec="#D6D3CE", lw=0.6, zorder=1))
    ax.text(4.0, 0.22,
            "indirect $a \\times b = 8.61$ · mediation proportion $= 50.1\\%$"
            " · Sobel $z = 2.89$ $(p = 0.004)$",
            ha="center", va="center", fontsize=8, zorder=2)

    fig.tight_layout()
    os.makedirs(OUTPUT, exist_ok=True)
    out = os.path.join(OUTPUT, "fig_mediation_path.png")
    save_both(fig, out, dpi=600, bbox_inches="tight", facecolor="white")
    save_both(fig, os.path.join(OUTPUT, "fig_mediation_path.pdf"),
                bbox_inches="tight", facecolor="white")   # vector for submission
    plt.close(fig)
    return out

if __name__ == "__main__":
    print("saved:", os.path.basename(fig_mediation()))