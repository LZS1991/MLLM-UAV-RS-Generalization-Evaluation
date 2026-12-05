# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Generate P0 figures for TPAMI Feature-Space paper (Sections V & VI).
v2 风格对齐版：字体 / legend / 图中文字标识 统一参照 X10_Step1d v3 终稿范式
------------------------------------------------------------------
**字体体系**（参照 X10 v3）：
- journal_style(base_size=9, dpi=600) 统一基础字号与输出分辨率；
- 各轴 ax.tick_params(labelsize=10)；
- 图中文字标识（区域标签、锚点标签、中介路径文字）fontsize=10 / 9；
**legend 体系**（参照 X10 v3）：
- fontsize=9, frameon=False, handletextpad=0.4, labelspacing=0.35；
- 诊断散点图 legend 移入图内空白区（右下红色分区），不再外挂右侧；
**图中文字标识体系**（参照 X10 v3）：
- HALO 白色描边保证文字在着色区/散点旁可读；
- LINE_KW 引线 zorder=2 低于散点(zorder=3)，从圆点背后穿过；
- CALLOUTS 固定标签槽 + straight/elbow 引线，确定性、零依赖、无交叉；
- 注意 V-4 为 log-x 轴，肘形引线间隙改用乘法因子(0.97/1.03)。
Figures produced:
fig_diagnostic_scatter.png   (V-4)  d2Frechet x R3, 3 geometric patterns
fig_layer_faceted.png        (V-7)  faceted R3 / NMI / k-NN vs normalized depth
fig_forest_effect_size.png   (VI-2) Cohen's d + 95% CI, 3 contrasts x 4 metrics
fig_mi_domain_paradigm.png   (VI-3) paradigm vs domain MI + n_bins sensitivity
fig_mediation_path.png       (VI-4) mediation path diagram (SS-Disc -> R3 -> kNN)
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
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Rectangle
from utils.palette import GROUP_ORDER, GROUP_COLORS, journal_style

journal_style(base_size=9, dpi=1200)

BASE = MANUSCRIPT_DIR
IMG = os.path.join(BASE, "images")
OUTPUT = "result"

SUM_CSV = os.path.join(BASE, "supporting_materials", "tables",
                       "feature_space_metrics_summary_per_model.csv")
# Layer data remains in the 07_Manuscript_latex supporting directory
DATA_ROOT = LEGACY_MANUSCRIPT_DIR
LAYER_CSV = os.path.join(DATA_ROOT, "支撑数据", "8_Layer_4_逐层特征分析",
                         "8.1 层深度效应分析", "layer_depth_effect_analysis.csv")
MI_CSV = os.path.join(BASE, "supporting_materials", "tables",
                      "mutual_information_matrix.csv")
MI_BINS_CSV = os.path.join(BASE, "supporting_materials", "tables",
                           "S16_mi_n_bins_sensitivity.csv")
MI_SWEEP_CSV = os.path.join(BASE, "supporting_materials", "tables",
                            "S16_mi_n_bins_full_sweep.csv")
EFFECT_DIR = os.path.join(BASE, "supporting_materials", "supplement", "S20.2_Family_Block")

# ---- Unified annotation style (cf. X10 v3) ----
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]
LINE_KW = dict(color="0.45", lw=0.6, zorder=2, solid_capstyle="round")  # 低于散点(3)
LEG_KW = dict(fontsize=9, handletextpad=0.4, labelspacing=0.35)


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
# V-4 diagnostic scatter (log-x axis, multiplicative elbow gaps)
# ----------------------------------------------------------------------
def fig_diagnostic_scatter(df):
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    ax.tick_params(labelsize=10)
    for g in GROUP_ORDER:
        sub = df[df.group == g]
        if len(sub):
            ax.scatter(sub.frechet_sq_mean, sub.R3_mean, s=40, color=GROUP_COLORS[g],
                       label=g, edgecolor="white", linewidth=0.4, zorder=3)

    xmin, xmax = 150, 4000
    r3_lo = 0.11
    # v4: thresholds updated to 670 and 0.28 (Section 3.5.2)
    # inconsistent with the text); remove the right-side filled region.
    CUT_F, CUT_R3 = 670, 0.28
    ax.set_xscale("log")
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(r3_lo, 0.88)
    ax.axvline(CUT_F, ls="--", lw=0.7, color="#888780", zorder=1)
    ax.axhline(CUT_R3, ls="--", lw=0.7, color="#888780", zorder=1)
    # ax.text(0.99, r3_med + 0.008, "median $\\bar{R}_3$=0.232", ha="right", va="bottom",
    #         fontsize=10, color="#5f5e5a", path_effects=HALO)

    # ---- Anchor annotation v3 (fixed label slots and leaders; slots in data coordinates) ----
    CALLOUTS = [
        # Top: GFM/MTP cluster with fan-out leaders
        ("MTP_ViT_B_RVSA",           "MTP-B",        1500, 0.430, "left", "elbow"),
        ("MTP_ViT_L_RVSA",           "MTP-L",        1500, 0.340, "left", "elbow"),
        ("GFM_SwinB",                "GFM",           430, 0.760, "left",  "elbow"),
        # Middle: Sentinel2-MI and DINOv3 series
        ("DINOv3-ViT-Large-lvd1689m", "DINOv3-L",     760, 0.300, "left", "elbow"),
        ("DINOv3-ViT-Base-lvd1689m", "DINOv3-B",      760, 0.352, "left", "elbow"),

        ("Sentinel2_SwinB_MI_RGB",   "Sentinel-2-MI",  760, 0.401, "left",  "elbow"),
        # Lower-left: RSP anchors with elbow leaders into the lower-middle blank area
        ("RSP-VitAEv2-S",            "RSP-ViTAEv2-S", 760, 0.440, "left",  "elbow"),
        ("RSP-RN-50",                "RSP-ResNet-50", 760, 0.480, "left",  "elbow"),
    ]
    for model, tag, tx, ty, ha, style in CALLOUTS:
        r = df[df.model == model]
        if not len(r):
            continue
        px, py = float(r.frechet_sq_mean.values[0]), float(r.R3_mean.values[0])
        if style == "elbow":
            x0 = tx * 0.97 if ha == "left" else tx * 1.03   # log 轴乘法间隙
            ax.plot([x0, px, px], [ty, ty, py], **LINE_KW)
        else:
            ax.plot([tx, px], [ty, py], **LINE_KW)
        ax.text(tx, ty, tag, fontsize=10, color="#2c2c2a", ha=ha, va="center",
                zorder=4, path_effects=HALO)

    # v4: remove three region labels no longer used in the text
    # The plane is partitioned into mechanism types.

    import matplotlib.ticker as mticker

    ax.set_xticks([150, 200, 300, 500, 1000, 2000, 3000])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.minorticks_off()  # 关闭无标签的次刻度短线上，避免轴底杂乱

    ax.set_xlabel("$d^2_{\\mathrm{Fr\\'echet}}$ (Log Scale)")
    ax.set_ylabel("$\\bar{R}_3$")
    # Move legend into the lower-right blank area
    # v4: move legend to the upper-right blank area
    ax.legend(loc="upper right", fontsize=8, handletextpad=0.3, labelspacing=0.25, framealpha=0.95)
    fig.tight_layout()
    out = os.path.join(OUTPUT, "fig_diagnostic_scatter.png")
    save_both(fig, out, bbox_inches="tight", pad_inches=0.05)
    fig_out = os.path.join(
        MANUSCRIPT_DIR, "images",
        "Fig_07_Geometric_Structure_Diagnosis.jpg")
    os.makedirs(os.path.dirname(fig_out), exist_ok=True)
    save_both(fig, fig_out, dpi=1200, bbox_inches="tight", pad_inches=0.05,
                pil_kwargs={"quality": 95})
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# V-7  faceted layer-wise evolution
# ----------------------------------------------------------------------
def fig_layer_faceted():
    df = pd.read_csv(LAYER_CSV)
    reps = ["DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-lvd1689m",
            "GFM_SwinB", "MTP_ViT_B_RVSA", "SelectiveMAE-ViT-Base-4M"]
    rep_color = {
        "DINOv3-ViT-Large-lvd1689m": "#2b6cb0",  # 蓝（SS-Disc(N) 组色，深=Large）
        "DINOv3-ViT-Base-lvd1689m": "#56B4E9",  # 天蓝（PRIMARY[5]，浅=Base，与 Large 拉开明度）
        "GFM_SwinB": "#c53030",  # 红（MIM(RS-GFM) 组色，保留）
        "MTP_ViT_B_RVSA": "#CC79A7",  # 红紫（PRIMARY[4]，从粉红彻底脱离红相）
        "SelectiveMAE-ViT-Base-4M": "#d69e2e",  # 金（MIM(RS) 组色，保留）
    }
    rep_tag = {"DINOv3-ViT-Base-lvd1689m": "DINOv3-B",
               "DINOv3-ViT-Large-lvd1689m": "DINOv3-L",
               "GFM_SwinB": "GFM", "MTP_ViT_B_RVSA": "MTP-B",
               "SelectiveMAE-ViT-Base-4M": "SelectiveMAE-B-4M"}

    def norm_depth(sub):
        stages = sorted(sub.stage.unique())
        mapping = {s: i + 1 for i, s in enumerate(stages)}
        return sub.assign(depth=sub.stage.map(mapping))

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2))
    metrics = [("pca_r3", "$\\bar{R}_3$"), ("nmi", "NMI"), ("knn_acc", "${k}$-NN Top-1")]

    # ---- Panel titles (numbered, with physical interpretation) ----
    panel_titles = [
        "(a) Variance concentration ($\\bar{R}_3$)",
        "(b) Semantic structuring (NMI)",
        "(c) Downstream quality (${k}$-NN)"
    ]

    for ax, (col, ylab), title in zip(axes, metrics, panel_titles):
        ax.tick_params(labelsize=10)
        for m in reps:
            sub = df[df.model_name == m]
            if not len(sub):
                continue
            sub = norm_depth(sub)
            g = sub.groupby("depth")[col].mean()
            ax.plot(g.index, g.values, marker="o", ms=3.5, lw=1.2,
                    color=rep_color[m], label=rep_tag[m])
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xlabel("Normalized Depth")
        ax.set_ylabel(ylab)
        ax.set_xlim(0.8, 4.2)
        ax.set_title(title, fontsize=10, pad=10, color="#2c2c2a")

    # ----- Single legend at the top -----
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.61, -0.00),  # 可微调 y 值（越大图例离子图越远）
        ncol=len(reps),
        **LEG_KW
    )

    # Use tight_layout with bbox_inches='tight'; external legends are included by savefig
    fig.tight_layout()

    # axes[2].legend(loc="lower right", bbox_to_anchor=(1.0, 0.41), ncol=1, **LEG_KW)
    out = os.path.join(OUTPUT, "fig_layer_faceted.png")
    save_both(fig, out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# VI-2  effect-size forest plot
# ----------------------------------------------------------------------
from matplotlib.lines import Line2D
from utils.palette import get_colors   # Okabe-Ito 色盲友好主色

def fig_forest():
    files = {"R1": "paradigm_effects_r1_mean.json",
             "R3": "paradigm_effects_R3_mean.json",
             "H_var": "paradigm_effects_H_var_mean.json",
             "R_mean": "paradigm_effects_R_mean_mean.json"}
    METRIC_DISP = {
        "R1":     "$\\bar{R}_1$",
        "R3":     "$\\bar{R}_3$",
        "H_var":  "$\\bar{H}_{\\mathrm{var}}$",
        "R_mean": "$\\bar{R}_{\\mathrm{mean}}$",
    }
    CONTRAST_DISP = {
        "Supervised_vs_SS-Discriminative": "Sup vs. SS-Disc",
        "Supervised_vs_MIM":               "Sup vs. MIM",
        "SS-Discriminative_vs_MIM":        "SS-Disc vs. MIM",
    }
    rows = []
    for metric, fn in files.items():
        with open(os.path.join(EFFECT_DIR, fn), encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.items():
            rows.append((metric, k, v["cohens_d"], v["ci_95_lower"], v["ci_95_upper"]))
    df = pd.DataFrame(rows, columns=["metric", "contrast", "d", "lo", "hi"])
    order_metric = ["R1", "R3", "H_var", "R_mean"]
    order_contrast = ["Supervised_vs_SS-Discriminative", "Supervised_vs_MIM",
                      "SS-Discriminative_vs_MIM"]
    df["metric"] = pd.Categorical(df.metric, order_metric, ordered=True)
    df["contrast"] = pd.Categorical(df.contrast, order_contrast, ordered=True)
    df = df.sort_values(["metric", "contrast"]).reset_index(drop=True)

    # ---- Colors: first three Okabe-Ito colors (blue/orange/green, colorblind-safe) ----
    CONTRAST_COLORS = dict(zip(order_contrast, get_colors(3)))
# To color by metric, enable the next line and change the color key
    # METRIC_COLORS = dict(zip(order_metric, get_colors(4)))

    ypos = np.arange(len(df))[::-1]
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    for y, (_, r) in zip(ypos, df.iterrows()):
        c = CONTRAST_COLORS[r.contrast]          # 按指标则改为 METRIC_COLORS[r.metric]
        ax.errorbar(r.d, y, xerr=[[r.d - r.lo], [r.hi - r.d]], fmt="o",
                    ms=4, color=c, elinewidth=1.0, capsize=2.5)
    for xv, lw in [(0, 1.0), (-0.8, 0.5), (-0.5, 0.5), (-0.2, 0.5),
                   (0.2, 0.5), (0.5, 0.5), (0.8, 0.5)]:
        ax.axvline(xv, lw=lw, color="#c9c7c1", zorder=0)
    ax.axvline(0, lw=1.0, color="#444441")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{METRIC_DISP[r.metric]}"
                        for r in df.itertuples()], fontsize=12)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("Cohen's d (Family-Block Bootstrap)", fontdict={'fontsize': 12})
    ax.set_xlim(-5.0, 13.5)
    ax.axvspan(-0.2, 0.2, color="#EAF3DE", alpha=0.5, zorder=0)

    # ---- Legend in the right blank area, styled to match error bars ----
    handles = [Line2D([0], [0], color=CONTRAST_COLORS[k], lw=1.0,
                      marker="o", ms=4, label=CONTRAST_DISP[k])
               for k in order_contrast]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1, 1),
              fontsize=10, handletextpad=0.4, labelspacing=0.35)

    fig.tight_layout()
    out = os.path.join(OUTPUT, "fig_forest_effect_size.png")
    save_both(fig, out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------
# VI-3  paradigm vs domain MI + n_bins sensitivity
# ----------------------------------------------------------------------
def fig_mi():
    mi = pd.read_csv(MI_CSV, index_col=0)
    mi.columns = [c.replace("_mean", "") for c in mi.columns]
    # Four geometric metrics; R_mean is a scale descriptor excluded from association analysis
    mi = mi.drop(columns=[c for c in mi.columns if c.lower() in ("r", "r_mean", "rmean")])
    sweep = pd.read_csv(MI_SWEEP_CSV)
    keep = [m for m in sweep["metric"].unique() if m.lower() not in ("r_mean", "r", "rmean")]
    sweep = sweep[sweep["metric"].isin(keep)]

    METRIC_DISP = {
        "r1":         "$\\bar{R}_1$",
        "R3":         "$\\bar{R}_3$",
        "H_var":      "$\\bar{H}_{\\mathrm{var}}$",
        "frechet_sq": "$\\overline{d^2_{\\mathrm{Fr\\'echet}}}$",
    }

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    ax = axes[0]
    ax.tick_params(labelsize=10)
    metrics = list(mi.columns)
    metrics_disp = [METRIC_DISP.get(c, c) for c in metrics]
    x = np.arange(len(metrics))
    w = 0.36
    ax.bar(x - w / 2, mi.loc["paradigm"], w, color="#2b6cb0", label="paradigm")
    ax.bar(x + w / 2, mi.loc["domain"], w, color="#c53030", label="domain")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_disp, fontsize=9)
    ax.set_xlabel("Feature-Space Metric")
    ax.set_ylabel("Mutual Information (nats)")
    ax.set_title("(a) Paradigm vs. Domain MI", fontsize=10, pad=10, color="#2c2c2a")
    ax.legend(loc="upper left", **LEG_KW)

    # Panel (b): fraction of metrics where domain leads, recomputed from the bin scan
    tab = (sweep.assign(lead=sweep.domain_MI > sweep.paradigm_MI)
                .groupby(["scope", "n_bins"])["lead"].sum().unstack(0) / float(len(keep)))
    bins_n = tab.index.values

    ax = axes[1]
    ax.tick_params(labelsize=10)
    ax.plot(bins_n, tab["full"].values, marker="o", color="#c53030", label="full set")
    ax.plot(bins_n, tab["excl_GFM_MTP"].values, marker="s", color="#2b6cb0", label="excl. GFM/MTP")
    ax.axhline(0.5, ls="--", lw=0.7, color="#888780")
    ax.set_xticks(bins_n.tolist())
    ax.set_xlabel("$n_{bins}$")
    ax.set_ylabel("Fraction of Metrics Where Domain > Paradigm")
    ax.set_ylim(0, 1.05)
    ax.set_title("(b) Discretization Sensitivity", fontsize=10, pad=10, color="#2c2c2a")
    ax.legend(loc="upper left", bbox_to_anchor=(0.65, 1), **LEG_KW)

    fig.tight_layout()
    out = os.path.join(BASE, "images", "Fig_13_Paradigm_vs_Domain_Mutual_Information.png")
    save_both(fig, out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


# ---- palette (Okabe-Ito, colour-blind safe, grayscale distinguishable) ------
BLUE      = "#0072B2"                 # mediated paths a, b
GREY      = "#888780"                 # residual direct path c'
NODE_FILL = "#E6F0F7"
NODE_EDGE = BLUE
HALO_BOX  = dict(fc="white", ec="none", alpha=0.85, pad=1.2)
OUTPUT    = "result"

# ----------------------------------------------------------------------
# VI-4  mediation path diagram
# ----------------------------------------------------------------------
def fig_mediation():
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5)
    nodes = {"A": (1.0, 1.0, "Paradigm\n(SS-Disc)"),
             "B": (4.0, 3.0, "R3\n(mediator)"),
             "C": (7.0, 1.0, "${k}$-NN Top-1")}
    for (x, y, t) in nodes.values():
        ax.add_patch(Rectangle((x - 0.9, y - 0.5), 1.8, 1.0, fc=NODE_FILL,
                               ec=NODE_EDGE, lw=0.6))
        ax.text(x, y, t, ha="center", va="center", fontsize=10, color="#2c2c2a")

    def arrow(p1, p2, color, lw=1.2, rad=0.0):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>",
                                     connectionstyle=f"arc3,rad={rad}",
                                     mutation_scale=9, lw=lw, color=color))

    arrow((0.5, 1.5), (3.1, 2.5), BLUE, 1.4)
    ax.text(0.1, 2, "$a = -0.075$ \n $(p = 0.215, ns)$",
            ha="center", va="center", fontsize=8, color=BLUE, bbox=HALO_BOX)

    arrow((4.9, 2.5), (7.0, 1.5), BLUE, 1.4)
    ax.text(7.5, 2, "$b = -133.8$ \n $(p < 0.001)$",
            ha="center", va="center", fontsize=8, color=BLUE, bbox=HALO_BOX)

    # ---------------- residual direct path c' (arc below nodes) -------------
    arrow((1.9, 1.0), (6.1, 1.0), BLUE, 1.1, rad=-0.28)
    ax.text(4.0, 1.3, "$c' = 7.17$ (direct) \n $(p = 0.507, ns)$",
            ha="center", va="top", fontsize=8, color=BLUE, bbox=HALO_BOX)

    fig.tight_layout()
    out = os.path.join(OUTPUT, "fig_mediation_path.png")
    save_both(fig, out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return out


if __name__ == "__main__":
    df = load_summary()
    for fn in [fig_diagnostic_scatter, fig_layer_faceted, fig_forest, fig_mi, fig_mediation]:
        p = fn(df) if fn is fig_diagnostic_scatter else fn()
        print("saved:", os.path.basename(p))