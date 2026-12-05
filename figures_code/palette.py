# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_HERE = _os.path.dirname(_os.path.abspath(__file__))
for _p in (_ROOT, _HERE):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
"""
utils/palette.py
统一期刊级调色板体系（Nature / TPAMI / TGRS 风格）
====================================================
四类调色板（低饱和 · 高区分 · 色盲友好 · 灰度可辨识）：
    PRIMARY      主色序列：折线/柱状多系列（Okabe-Ito 8 色）
    CATEGORICAL  分类色序列：范式×域 9 组 / 范式 / 域
    DIVERGING    发散色序列：热力图/相关矩阵（RdBu，中心 0）
    SEQUENTIAL   渐变色序列：连续变量（cividis + Blues 0..1）

用法：
    from utils.palette import get_colors, get_cmap, group_color, journal_style
    journal_style()                       # 套用期刊全局样式
    cols = get_colors(6)                  # 取 6 个主色
    plt.imshow(M, cmap=get_cmap("diverging"))
    plt.bar(..., color=group_color("SS-Disc(N)"))
"""
from result_saver import save_both
import itertools

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ----------------------------------------------------------------------
# 1. Primary palette (Okabe-Ito, colorblind-safe)
# ----------------------------------------------------------------------
PRIMARY = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

# Continuation colors beyond 8 series (Paul Tol muted)
_PRIMARY_EXTEND = [
    "#332288", "#88CCEE", "#44AA99", "#117733",
    "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499",
]

# Low-saturation option (Paul Tol muted)
MUTED = _PRIMARY_EXTEND

# ----------------------------------------------------------------------
# 2. Categorical palette (9 paradigm x domain groups)
# ----------------------------------------------------------------------
GROUP_ORDER = [
    "SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "MIM(RS-GFM)",
    "Sup(N)", "Sup(RS)", "Sup(RS-MTP)", "Sup(Aer)",
]

GROUP_COLORS = {
    "SS-Disc(N)":  "#0072B2",
    "SS-Disc(RS)": "#56B4E9",
    "MIM(N)":      "#E69F00",
    "MIM(RS)":     "#D55E00",
    "MIM(RS-GFM)": "#882255",
    "Sup(N)":      "#009E73",
    "Sup(RS)":     "#44AA99",
    "Sup(RS-MTP)": "#CC79A7",
    "Sup(Aer)":    "#332288",
}

PARADIGM_COLORS = {
    "SS-Discriminative": "#0072B2",
    "MIM":               "#E69F00",
    "Supervised":        "#009E73",
}

DOMAIN_COLORS = {
    "NaturalScene":        "#0072B2",
    "RemoteSensingSat":    "#D55E00",
    "RemoteSensingAerial": "#332288",
    "RemoteSensing":       "#44AA99",
}

# ----------------------------------------------------------------------
# 3. Diverging palette (ColorBrewer RdBu, centered at 0)
# ----------------------------------------------------------------------
_DIVERGING_ANCHORS = ["#2166AC", "#67A9CF", "#F7F7F7", "#EF8A62", "#B2182B"]
DIVERGING = LinearSegmentedColormap.from_list("journal_diverging", _DIVERGING_ANCHORS, N=256)

# ----------------------------------------------------------------------
# 4. Sequential palette
# ----------------------------------------------------------------------
SEQUENTIAL = "cividis"  # 通用连续变量（色盲 + 灰度 + 感知均匀）

_SEQUENTIAL_POS_ANCHORS = ["#F7FBFF", "#9ECAE1", "#6BAED6", "#2171B5", "#08306B"]
SEQUENTIAL_POS = LinearSegmentedColormap.from_list("journal_seq_pos", _SEQUENTIAL_POS_ANCHORS, N=256)

# ----------------------------------------------------------------------
# Collect colormaps and register them with matplotlib
# ----------------------------------------------------------------------
PALETTE = {
    "primary": PRIMARY,
    "primary_ext": PRIMARY + _PRIMARY_EXTEND,
    "muted": MUTED,
    "group": GROUP_COLORS,
    "group_order": GROUP_ORDER,
    "paradigm": PARADIGM_COLORS,
    "domain": DOMAIN_COLORS,
    "cmap": {
        "diverging": DIVERGING,           # 相关矩阵，中心 0
        "sequential": SEQUENTIAL,         # 通用连续变量
        "sequential_pos": SEQUENTIAL_POS,  # 0..1 幅度热力图
    },
}


def _register_cmaps():
    """Register a custom colormap with matplotlib by name."""
    for name, cmap in PALETTE["cmap"].items():
        if hasattr(cmap, "name") and not isinstance(cmap, str):
            try:
                mpl.colormaps.register(cmap, name=f"journal_{name}", force=True)
            except Exception:
                pass


_register_cmaps()


# ----------------------------------------------------------------------
# Unified call interface
# ----------------------------------------------------------------------
def get_colors(n, name="primary", as_hex=True):
    """取 n 个主色。name: primary / muted / primary_ext。"""
    src = PALETTE.get(name, PRIMARY)
    if n > len(src):
        src = PALETTE["primary_ext"]
    return list(src[:n]) if as_hex else [mpl.colors.to_rgb(c) for c in src[:n]]


def color_cycle(name="primary"):
    """Return an infinite color iterator."""
    return itertools.cycle(PALETTE.get(name, PRIMARY))


def group_color(group):
    """Return a color by paradigm x domain group name; unknown groups are gray."""
    return PALETTE["group"].get(group, "#888888")


def group_colors(groups=None):
    """Return colors in a given group order (default GROUP_ORDER)."""
    groups = groups or GROUP_ORDER
    return [group_color(g) for g in groups]


def get_cmap(name="diverging"):
    """取发散/顺序 cmap。name: diverging / sequential / sequential_pos。"""
    return PALETTE["cmap"].get(name, DIVERGING)


# ----------------------------------------------------------------------
# Journal style (Nature / TPAMI)
# ----------------------------------------------------------------------
def journal_style(font_family="Arial", base_size=9, dpi=300):
    """Apply a compact, low-saturation journal style. Call once per script."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [font_family, "Helvetica", "DejaVu Sans"],
        "font.size": base_size,
        "axes.titlesize": base_size,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 1,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#000000",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "axes.grid": False,
        "figure.dpi": 150,
        "savefig.dpi": dpi,
        "savefig.bbox": "tight",
        "axes.unicode_minus": False,
    })


def set_seaborn():
    """Apply seaborn-style ticks and the primary color cycle."""
    try:
        import seaborn as sns
        sns.set_theme(style="ticks", font="Arial", rc={
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
        })
        sns.set_palette(PALETTE["primary"])
    except ImportError:
        pass


def preview(save_path="palette_preview.png"):
    """Render previews of the four palette families."""
    import numpy as np
    fig, axes = plt.subplots(4, 1, figsize=(6, 4), gridspec_kw={"hspace": 0.9})
    items = [
        ("PRIMARY (multi-series)", PALETTE["primary"]),
        ("CATEGORICAL (9 groups)", [PALETTE["group"][g] for g in GROUP_ORDER]),
        ("DIVERGING (RdBu)", None),
        ("SEQUENTIAL (cividis / Blues)", None),
    ]
    for ax, (title, cols) in zip(axes, items):
        if cols is not None:
            for i, c in enumerate(cols):
                ax.add_patch(mpl.patches.Rectangle((i, 0), 1, 1, color=c))
            ax.set_xlim(0, len(cols))
            ax.set_ylim(0, 1)
        else:
            grad = np.linspace(0, 1, 256).reshape(1, -1)
            cm = DIVERGING if "DIVERG" in title else SEQUENTIAL_POS
            ax.imshow(grad, aspect="auto", cmap=cm)
            ax.set_yticks([])
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    save_both(fig, save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"palette preview saved: {save_path}")


if __name__ == "__main__":
    preview()
