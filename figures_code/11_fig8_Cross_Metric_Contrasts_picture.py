# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fig. 8  Cross-metric contrasts between SS-Disc(N) and Sup(N)
=============================================================
面向 ISPRS Journal of Photogrammetry and Remote Sensing 投稿稿件的图 8。
输出 images/Fig_08_Cross_Metric_Contrasts.png，正文用 \\includegraphics[width=8.8cm] 引用。

设计要点（2026-11-01 重绘，替换原 Fig_08_Semantic_Chain_Amplification）：
  1. 原图把 ΔR3（无量纲）、ΔNMI（无量纲）与 k-NN 百分点差画在同一根纵轴上，
     并标注「×2.3」，会被审稿人判为跨量纲比较。新版拆成三个独立面板，各自刻度。
  2. 每个数据集画一条水平线段，左端 Sup(N) 组均值，右端 SS-Disc(N) 组均值，
     用来展示方向是否逐数据集一致，而不只是报一个池化差值。
  3. 脚本内置断言：三个指标在六个数据集上 SS-Disc(N) 必须全部高于 Sup(N)。
     若哪天数据更新后方向翻转，脚本会直接报错而不是静默出图。

输入（三份表，默认取自稿件 supporting_materials/tables）：
  - H_var_recomputed_per_dataset.csv    每模型×数据集的 R1/R3/H_var（R3 用此表，权威源）
  - S13.1_clustering_metrics.csv        每模型×数据集的 NMI（"mean±std" 字符串，取均值）
  - S13.2_kNN_metrics_summary.csv       每模型×数据集的 k-NN Top-1（取 k=5）

用法：
  python 11_fig8_Cross_Metric_Contrasts_picture.py
  python 11_fig8_Cross_Metric_Contrasts_picture.py --tables <dir> --out <png>

创建日期: 2026-11-01
"""

from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ===================== 1. Paths =====================
DEFAULT_TABLES_DIR = os.path.join(MANUSCRIPT_DIR, "supporting_materials", "tables")
DEFAULT_OUT = os.path.join(MANUSCRIPT_DIR, "images", "Fig_08_Cross_Metric_Contrasts.png")

# ===================== 2. Model groups (nine groups of Table 4) =====================
GROUP_MAP = {
    # SS-Discriminative + NaturalScene
    "DINOv3-ViT-Base-lvd1689m": "SS-Disc(N)",
    "DINOv3-ViT-Large-lvd1689m": "SS-Disc(N)",
    # SS-Discriminative + RemoteSensing
    "DINOv3-ViT-Large-sat493m": "SS-Disc(RS)",
    "RSP-RN-50": "SS-Disc(RS)",
    "RSP-Swin-T": "SS-Disc(RS)",
    "RSP-VitAEv2-S": "SS-Disc(RS)",
    # MIM + NaturalScene
    "microsoft-beit-base": "MIM(N)",
    "microsoft-beit-large": "MIM(N)",
    "timm-eva02-base": "MIM(N)",
    "timm-eva02-large": "MIM(N)",
    "facebook-vit-mae-base": "MIM(N)",
    "facebook-vit-mae-large": "MIM(N)",
    # MIM + RemoteSensing
    "SelectiveMAE-ViT-Base-4M": "MIM(RS)",
    "SelectiveMAE-ViT-Base-13M": "MIM(RS)",
    "SelectiveMAE-ViT-Large-4M": "MIM(RS)",
    "SelectiveMAE-ViT-Large-13M": "MIM(RS)",
    "SatMAEPP_rgb": "MIM(RS)",
    # MIM mixtures (GFM listed separately, excluded here)
    "GFM_SwinB": "MIM(RS-GFM)",
    # Supervised + NaturalScene
    "google-vit-base": "Sup(N)",
    "google-vit-large": "Sup(N)",
    "facebook-convnext-base": "Sup(N)",
    "facebook-convnext-large": "Sup(N)",
    "microsoft-swinv2-base": "Sup(N)",
    "microsoft-swinv2-large": "Sup(N)",
    "timm-deit3_base": "Sup(N)",
    "timm-deit3_large": "Sup(N)",
    # Supervised + RemoteSensing（Sentinel2）
    "Sentinel2_SwinB_SI_RGB": "Sup(RS)",
    "Sentinel2_SwinB_MI_RGB": "Sup(RS)",
    # Multi-task targets (MTP listed separately, excluded here)
    "MTP_ViT_B_RVSA": "Sup(RS-MTP)",
    "MTP_ViT_L_RVSA": "Sup(RS-MTP)",
    # Supervised + Aerial
    "Aerial_SwinB_SI": "Sup(Aer)",
    "Aerial_SwinB_MI": "Sup(Aer)",
}

DATASET_ORDER = ["AID", "Million_AID", "MLRSNetDataset",
                 "NWPU-RESISC45", "UCMerced_LandUse", "HelloRS32"]
DATASET_LABEL = {"AID": "AID", "Million_AID": "Million-AID", "MLRSNetDataset": "MLRSNet",
                 "NWPU-RESISC45": "NWPU-RESISC45", "UCMerced_LandUse": "UCMerced",
                 "HelloRS32": "HelloRS32"}

# Share GROUP_COLORS with X11_figP1
COLOR_A = "#2b6cb0"   # SS-Disc(N)
COLOR_B = "#38a169"   # Sup(N)


def _add_group(df, model_col):
    """挂上九组标签。

    源表 H_var_recomputed_per_dataset.csv 里有 32 行被误标成 AID、模型名带 `_Million` 后缀，
    其 H_var / r1 / R3 / d_feat / N 与同模型在 Million_AID 上的数值逐位相同，属导出时的
    重复行（dataset 列被写成 AID）。这些行先剔除，否则 AID 的组均值会被 Million-AID 的
    数值污染。校验见 check_source()。
    """
    df = df.copy()
    dup = df[model_col].astype(str).str.endswith("_Million")
    if dup.any():
        print("[warn] drop %d rows with `_Million` model aliases (source dataset mislabeled as AID)"
              % int(dup.sum()))
        df = df[~dup]
    df["group"] = df[model_col].map(GROUP_MAP)
    missing = df.loc[df["group"].isna(), model_col].unique()
    if len(missing):
        raise KeyError("Models missing from GROUP_MAP: %s" % sorted(missing))
    return df


def check_source(tables_dir):
    """Check source table structure: 32 models x 6 datasets, no duplicate keys."""
    path = os.path.join(tables_dir, "H_var_recomputed_per_dataset.csv")
    d = pd.read_csv(path, encoding="utf-8-sig")
    d = d[~d.model.astype(str).str.endswith("_Million")]
    n_model, n_ds = d.model.nunique(), d.dataset.nunique()
    dup = d.duplicated(subset=["model", "dataset"]).sum()
    print("[check] %s: %d rows, %d models, %d datasets, %d duplicate keys"
          % (os.path.basename(path), len(d), n_model, n_ds, dup))
    assert dup == 0, "Found duplicate (model, dataset) pairs"
    assert n_ds == 6, "Expected 6 datasets, found %d" % n_ds


def load_series(tables_dir):
    """Return [(bold label, (a_series, b_series)), ...] with a=SS-Disc(N), b=Sup(N)."""
    # --- R3 ---
    r3 = pd.read_csv(os.path.join(tables_dir, "H_var_recomputed_per_dataset.csv"),
                     encoding="utf-8-sig")
    r3 = _add_group(r3, "model")
    r3_a = r3[r3.group == "SS-Disc(N)"].groupby("dataset")["R3"].mean()
    r3_b = r3[r3.group == "Sup(N)"].groupby("dataset")["R3"].mean()

    # --- NMI (values formatted as "0.8163±0.0131") ---
    cl = pd.read_csv(os.path.join(tables_dir, "S13.1_clustering_metrics.csv"),
                     encoding="utf-8-sig")
    cl["nmi"] = cl["NMI(mean±std)"].astype(str).str.split("±").str[0].astype(float)
    cl = _add_group(cl, "Model")
    nmi_a = cl[cl.group == "SS-Disc(N)"].groupby("Dataset")["nmi"].mean()
    nmi_b = cl[cl.group == "Sup(N)"].groupby("Dataset")["nmi"].mean()

    # --- k-NN Top-1, k=5 ---
    kn = pd.read_csv(os.path.join(tables_dir, "S13.2_kNN_metrics_summary.csv"),
                     encoding="utf-8-sig")
    kn = kn[kn["k"] == 5]
    kn = _add_group(kn, "Model")
    knn_a = kn[kn.group == "SS-Disc(N)"].groupby("Dataset")["Top1_mean"].mean()
    knn_b = kn[kn.group == "Sup(N)"].groupby("Dataset")["Top1_mean"].mean()

    return [("$\\bar{R}_3$", (r3_a, r3_b)),
            ("NMI", (nmi_a, nmi_b)),
            ("k-NN Top-1 (%)", (knn_a, knn_b))]


def check(series):
    """Check that all six datasets are present and SS-Disc(N) exceeds Sup(N) on each."""
    report = []
    for label, (a, b) in series:
        for ds in DATASET_ORDER:
            if ds not in a.index or ds not in b.index:
                raise KeyError("Dataset %s missing in %s (a=%s, b=%s)"
                               % (ds, label, ds in a.index, ds in b.index))
        gaps = np.array([a[d] - b[d] for d in DATASET_ORDER])
        if not np.all(gaps > 0):
            raise AssertionError("%s has datasets where SS-Disc(N) is not above Sup(N): %s"
                                 % (label, dict(zip(DATASET_ORDER, np.round(gaps, 4)))))
        report.append((label, gaps))
    return report


def draw(series, out_path):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 1200, "savefig.dpi": 1200,
    })

    tags = ["(a)", "(b)", "(c)"]
    fig, axes = plt.subplots(1, 3, figsize=(6, 2.55), sharey=True,
                             gridspec_kw={"wspace": 0.10})
    y = np.arange(len(DATASET_ORDER))[::-1]

    for ax, tag, (label, (a, b)) in zip(axes, tags, series):
        va = np.array([a[d] for d in DATASET_ORDER])
        vb = np.array([b[d] for d in DATASET_ORDER])
        for yi, xa, xb in zip(y, va, vb):
            ax.plot([xb, xa], [yi, yi], color="#b8b8b3", lw=1.2, zorder=1,
                    solid_capstyle="round")
        ax.scatter(vb, y, s=18, color=COLOR_B, zorder=3,
                   edgecolor="white", linewidth=0.4)
        ax.scatter(va, y, s=18, color=COLOR_A, zorder=3,
                   edgecolor="white", linewidth=0.4)
        ax.set_title("%s %s" % (tag, label), pad=4)
        lo, hi = min(va.min(), vb.min()), max(va.max(), vb.max())
        pad = 0.10 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.tick_params(axis="x", length=2)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DATASET_LABEL[d] for d in DATASET_ORDER])
    axes[0].set_ylim(-0.6, len(DATASET_ORDER) - 0.4)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)

    handles = [plt.Line2D([], [], marker="o", ls="", markersize=4.5,
                          color=COLOR_A, label="SS-Disc(N)"),
               plt.Line2D([], [], marker="o", ls="", markersize=4.5,
                          color=COLOR_B, label="Sup(N)")]
    fig.legend(handles=handles, loc="upper left", ncol=1, frameon=False, fontsize=8,
               bbox_to_anchor=(0.85, 0.9), handletextpad=0.3, labelspacing=0.6)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    save_both(fig, out_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Render Fig. 8 of the ISPRS manuscript")
    ap.add_argument("--tables", default=DEFAULT_TABLES_DIR, help="Directory with three input CSV files")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output PNG path")
    args = ap.parse_args()

    check_source(args.tables)
    series = load_series(args.tables)
    report = check(series)

    print("Per-dataset SS-Disc(N) minus Sup(N) differences (expected positive):")
    for label, gaps in report:
        print("  %-16s %s" % (label, np.round(gaps, 4)))
    print("  Pooled group mean difference: %s" % ", ".join(
        "%s=%.4f" % (lb, (np.mean([a[d] for d in DATASET_ORDER]) -
                          np.mean([b[d] for d in DATASET_ORDER])))
        for lb, (a, b) in series))

    draw(series, args.out)
    print("saved:", args.out)
    from PIL import Image
    print("size:", Image.open(args.out).size)


if __name__ == "__main__":
    main()
