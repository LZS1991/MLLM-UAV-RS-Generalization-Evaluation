# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Generate P1 figures for TPAMI Feature-Space paper (Sections V & VI).

2026-09-07 方案A revision: the two data files below now point to
supporting_materials/tables/ of the workspace, where H_var was recomputed
strictly per Eq.(3) of the main text (H_var = -sum p_i ln p_i). Fig.2(b) shows
the corrected group-level H_var column and Fig.11 the corrected 4x4 Spearman
matrix (H_var vs R1/R3: -0.80 / -0.91 instead of the legacy ~0 "orthogonality").

Figures produced:
  fig_pca_group_bar_heatmap.png    (V-1)  R3 grouped bar + 9x5 PCA-metric heatmap
  fig_domain_delta_diverging.png   (V-2)  D1-D4 domain-effect diverging bars
  fig_spearman_heatmap.png         (VI-1) 4x4 Spearman correlation heatmap
  fig_semantic_chain.png           (V-5c) semantic-chain amplification (R3 -> NMI -> kNN)
"""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

BASE = MANUSCRIPT_DIR
IMG = os.path.join(BASE, "images")
OUTPUT = "./result"
SUM_CSV = os.path.join(BASE, "supporting_materials", "tables",
                       "feature_space_metrics_summary_per_model.csv")
SPEAR_CSV = os.path.join(BASE, "supporting_materials", "tables",
                         "S20.3_spearman_correlation.csv")
CLUSTER_CSV = os.path.join(BASE, "supporting_materials", "tables", "S13.1_clustering_metrics.csv")
KNN_CSV = os.path.join(BASE, "supporting_materials", "tables", "S13.2_kNN_metrics_summary.csv")

GROUP_ORDER = ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "MIM(RS-GFM)",
               "Sup(N)", "Sup(RS)", "Sup(RS-MTP)", "Sup(Aer)"]
GROUP_COLORS = {
    "SS-Disc(N)": "#2b6cb0", "SS-Disc(RS)": "#2c7a7b", "MIM(N)": "#805ad5",
    "MIM(RS)": "#d69e2e", "MIM(RS-GFM)": "#c53030", "Sup(N)": "#38a169",
    "Sup(RS)": "#dd6b20", "Sup(RS-MTP)": "#d53f8c", "Sup(Aer)": "#718096",
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "figure.dpi": 1200, "savefig.dpi": 1200,
    "axes.spines.top": False, "axes.spines.right": False,
})


def get_group(model, paradigm, domain):
    m = model.lower()
    if "gfm" in m:
        return "MIM(RS-GFM)"
    if "mtp" in m:
        return "Sup(RS-MTP)"
    if paradigm == "SS-Discriminative" and domain == "NaturalScene":
        return "SS-Disc(N)"
    if paradigm == "SS-Discriminative":
        return "SS-Disc(RS)"
    if paradigm == "MIM" and domain == "NaturalScene":
        return "MIM(N)"
    if paradigm == "MIM":
        return "MIM(RS)"
    if paradigm == "Supervised" and domain == "NaturalScene":
        return "Sup(N)"
    if paradigm == "Supervised" and domain == "RemoteSensingAerial":
        return "Sup(Aer)"
    if paradigm == "Supervised":
        return "Sup(RS)"
    return "Other"


def load_summary():
    df = pd.read_csv(SUM_CSV)
    df["group"] = [get_group(r.model, r.paradigm, r.domain) for r in df.itertuples()]
    return df


# ----------------------------------------------------------------------
# V-1  PCA grouped bar + heatmap
# ----------------------------------------------------------------------
def _fmt(v):
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fig_pca(df):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4),
                             gridspec_kw={"width_ratios": [1, 1.25]},
                             constrained_layout=True)
    # Panel spacing: wspace=column gap (inches), w_pad=axes padding
    fig.set_constrained_layout_pads(wspace=0.05, hspace=0.00,
                                    w_pad=0.04, h_pad=0.04)
    ax = axes[0]
    gmean = df.groupby("group")["R3_mean"].agg(["mean", "std"]).reindex(GROUP_ORDER)
    x = np.arange(len(GROUP_ORDER))
    colors = [GROUP_COLORS[g] for g in GROUP_ORDER]
    ax.bar(x, gmean["mean"], yerr=gmean["std"], color=colors, edgecolor="white",
           linewidth=0.4, capsize=2, error_kw={"lw": 0.7, "ecolor": "#888780"})
    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_ORDER, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("$\\bar{R}_3$")
    ax.set_title("(a) $\\bar{R}_3$ by Group")
    ax.set_ylim(0, 0.75)

    ax = axes[1]
    metrics = [("r1_mean", "$\\bar{R}_1$"), ("R3_mean", "$\\bar{R}_3$"),
               ("H_var_mean", "$\\bar{H}_{var}$"),
               ("frechet_sq_mean", "$\\overline{d^2_{\\mathrm{Fr\\'echet}}}$")]
    M = np.zeros((len(GROUP_ORDER), len(metrics)))
    for i, g in enumerate(GROUP_ORDER):
        sub = df[df.group == g]
        for j, (m, _) in enumerate(metrics):
            M[i, j] = sub[m].mean()
    # z-score per column
    Z = (M - M.mean(axis=0)) / M.std(axis=0)
    im = ax.imshow(Z.T, aspect="auto", cmap="RdBu_r", vmin=-2.0, vmax=2.0)
    ax.set_xticks(range(len(GROUP_ORDER)))
    ax.set_xticklabels(GROUP_ORDER, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels([m[1] for m in metrics], fontsize=8)
    TEXT_THRESHOLD = 1.2  # z-score 阈值，超过此值背景较深，用白色文字
    for i in range(len(GROUP_ORDER)):
        for j in range(len(metrics)):
            z_val = Z[i, j]
            # Choose text color by absolute z-score
            text_color = "white" if abs(z_val) > TEXT_THRESHOLD else "#2c2c2a"
            ax.text(i, j, _fmt(M[i, j]), ha="center", va="center",
                    fontsize=6.5, color=text_color,
                    fontweight="bold" if abs(z_val) > TEXT_THRESHOLD else "normal")
    ax.set_title("(b) Feature-Space Metric Profile (z-scored)")
    fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02, label="z-score")
    out = os.path.join(BASE, "images", "Fig_02_Per_Group_PCA_Profile.png")
    save_both(fig, out, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# V-2  D1-D4 domain-effect diverging bars
# ----------------------------------------------------------------------
def fig_domain_delta(df):
    pairs = {
        "D1 (N vs RS)": ("DINOv3-ViT-Large-lvd1689m", "DINOv3-ViT-Large-sat493m"),
        "D2 (N vs RS)": ("facebook-vit-mae-large", "SelectiveMAE-ViT-Large-13M"),
        "D3 (N vs RS)": ("microsoft-swinv2-base", "Sentinel2_SwinB_SI_RGB"),
        "D4 (N vs Aer)": ("microsoft-swinv2-base", "Aerial_SwinB_SI"),
    }
    dr1, dr3 = [], []
    for name, (a, b) in pairs.items():
        ra = df[df.model == a].iloc[0]
        rb = df[df.model == b].iloc[0]
        dr1.append(rb.r1_mean - ra.r1_mean)
        dr3.append(rb.R3_mean - ra.R3_mean)
    labels = list(pairs.keys())
    x = np.arange(len(labels))
    w = 0.36
    # fig, ax = plt.subplots(figsize=(6.4, 2.8))
    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    b1 = ax.bar(x - w / 2, dr1, w, color="#2b6cb0", label=r"$\Delta \bar{R}_1$")
    b3 = ax.bar(x + w / 2, dr3, w, color="#c53030", label=r"$\Delta \bar{R}_3$")
    ax.axhline(0, color="#444441", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel(r"$\Delta$ (RS/Aer $-$ Natural)")
    ax.legend(loc="lower right", ncol=2)

# Reserve vertical margins so annotations stay inside the axes
    lo, hi = min(dr1 + dr3), max(dr1 + dr3)
    ax.set_ylim(lo - 0.015, hi + 0.015)

# Negative labels near the bar bottom (va='top' plus small offset)
    for bars in (b1, b3):
        for r in bars:
            h = r.get_height()
            if abs(h) < 5e-4:          # 顺带避免 "-0.000" 这种显示
                h = 0.0
            ax.annotate(f"{h:+.3f}", (r.get_x() + r.get_width() / 2, h),
                        textcoords="offset points",
                        xytext=(0, 3 if h >= 0 else -3),
                        ha="center", va="bottom" if h >= 0 else "top",
                        fontsize=7)
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.3)
    out = os.path.join(OUTPUT, "fig_domain_delta_diverging.png")
    save_both(fig, out, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# VI-1  Spearman heatmap (4x4)
# ----------------------------------------------------------------------
def fig_spearman():
    s = pd.read_csv(SPEAR_CSV, index_col=0)
    order = ["r1_mean", "R3_mean", "H_var_mean", "R_mean_mean"]
    s = s.loc[order, order]
    s.index = ["$\\bar{R}_1$", "$\\bar{R}_3$", "$\\bar{H}_{var}$", "$\\bar{R}_{mean}$"]
    s.columns = s.index
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(s.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(s.columns, fontsize=12)
    ax.set_yticklabels(s.index, fontsize=12)
# Dynamic text color (Spearman in [-1, 1], threshold 0.6)
    TEXT_THRESHOLD = 0.6
    for i in range(4):
        for j in range(4):
            val = s.iloc[i, j]
            text_color = "white" if abs(val) > TEXT_THRESHOLD else "#2c2c2a"
            fontweight = "bold" if abs(val) > TEXT_THRESHOLD else "normal"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=text_color, fontweight=fontweight)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, label="Spearman $\\rho$")
    # Set font size
    cbar.set_label("Spearman $\\rho$", fontsize=12)  # 标签字体
    cbar.ax.tick_params(labelsize=10)  # 刻度字体

    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.3)
    out = os.path.join(OUTPUT, "fig_spearman_heatmap.png")
    save_both(fig, out, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# V-5c  semantic-chain amplification
# ----------------------------------------------------------------------
def fig_semantic_chain():
    # SS-Disc(N) vs Sup(N) gaps along the semantic chain, computed dynamically
    # from the summary CSV (R3), S14 clustering (NMI) and S14 k-NN (k=5 Top-1).
    sdf = load_summary()
    mg = {r.model: (r.paradigm, r.domain) for r in sdf.itertuples()}

    def grp(m):
        if m in mg:
            p, d = mg[m]
            return get_group(m, p, d)
        return "Other"

    # (1) R3 (geometric) gap
    r3_a = sdf[sdf.group == "SS-Disc(N)"]["R3_mean"].mean()
    r3_b = sdf[sdf.group == "Sup(N)"]["R3_mean"].mean()
    g_r3 = r3_a - r3_b

    # (2) NMI (clustering) gap
    cdf = pd.read_csv(CLUSTER_CSV)
    cdf["nmi"] = cdf["NMI(mean±std)"].map(lambda s: float(str(s).split("±")[0]))
    cdf["g"] = [grp(m) for m in cdf["Model"]]
    nmi_a = cdf[cdf.g == "SS-Disc(N)"]["nmi"].mean()
    nmi_b = cdf[cdf.g == "Sup(N)"]["nmi"].mean()
    g_nmi = nmi_a - nmi_b

    # (3) k-NN Top-1 (k=5) gap
    kdf = pd.read_csv(KNN_CSV)
    kdf = kdf[kdf["k"] == 5]
    kdf["g"] = [grp(m) for m in kdf["Model"]]
    knn_a = kdf[kdf.g == "SS-Disc(N)"]["Top1_mean"].mean()
    knn_b = kdf[kdf.g == "Sup(N)"]["Top1_mean"].mean()
    g_knn = knn_a - knn_b

    gaps = [g_r3, g_nmi, g_knn]
    ratio = g_nmi / g_r3
    # Keep all labels in one math environment with \text{} for roman text
    stages = [r"$\bar{R}_3\ (\text{geometric})$",
              r"$\text{NMI}\ (\text{clustering})$",
              r"$k\text{-NN Top-1}\ (\%)$"]
    colors = ["#2b6cb0", "#805ad5", "#c53030"]
    # fig, ax = plt.subplots(figsize=(5.6, 2.6))
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.tick_params(axis='y', labelsize=10)  # 例如设为10

    x = np.arange(len(stages))
    ax.bar(x, gaps, color=colors, edgecolor="white", width=0.55)
    ax.set_ylim(0, max(gaps) * 1.12)  # 顶部留白，5.87 标签不贴边

    for xi, g in zip(x, gaps):
        ax.annotate(f"{g:.3f}" if g < 1 else f"{g:.2f}", (xi, g),
                    textcoords="offset points", xytext=(0, 3),
                    ha="center", va="bottom", fontsize=10)

# Move the ratio annotation into the blank area above the small bar
    # va='bottom' places text above the arrow origin
    y_tip = max(g_r3, g_nmi) + 0.08  # 箭头尖端：略高于两个小 bar
    y_txt = y_tip + 0.9  # 文字：与箭头拉开距离
    ax.annotate(f"$\\times${ratio:.1f}", xy=(0.5, y_tip), xytext=(0.5, y_txt),
                ha="center", va="bottom", fontsize=10, color="#805ad5",
                arrowprops=dict(arrowstyle="->", color="#805ad5", lw=0.8,
                                shrinkA=0, shrinkB=2))
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=10)
    ax.set_ylabel("SS-Disc(N) $-$ Sup(N) Gap")
    fig.tight_layout(pad=0.3, w_pad=0.3, h_pad=0.3)
    out = os.path.join(OUTPUT, "fig_semantic_chain.png")
    save_both(fig, out, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    return out


if __name__ == "__main__":
    df = load_summary()
    for fn in [fig_pca, fig_domain_delta, fig_spearman, fig_semantic_chain]:
        p = fn(df) if fn in (fig_pca, fig_domain_delta) else fn()
        print("saved:", os.path.basename(p))
