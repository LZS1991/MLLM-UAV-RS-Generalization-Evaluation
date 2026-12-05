# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from utils.config import Config, get_cmap

# Matplotlib font settings
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 优先用支持全符号的字体
plt.rcParams['axes.unicode_minus'] = False

config = Config()
# -------------------------- Configuration (unchanged) --------------------------
CROSS_COMPARISON_RESULT_PATH = config.RESULT_DIR + "./results/05_Step2_cross_dataset_PCA_comparison/"
HEATMAP_SAVE_DIR = config.RESULT_DIR + "./results/05_Step3_PCA_visualization/"


# -------------------------- Core functions --------------------------
def load_and_process_summary():
    """Load the summary table and split data by type."""
    # Load summary table
    summary_csv_path = os.path.join(CROSS_COMPARISON_RESULT_PATH, "multi_dataset_pca_var_mmd_summary.csv")
    df = pd.read_csv(summary_csv_path, encoding="utf-8-sig")

    # Split data into three types
    df_mapped = df[df["type"] == "Mapped PCA"].copy()
    df_joint = df[df["type"] == "Joint PCA"].copy()
    df_full_joint = df[df["type"] == "Full-joint PCA"].copy()

    return df_mapped, df_joint, df_full_joint


def prepare_mmd_heatmap_data(df, is_full_joint=False):
    """
    Prepare heatmap data.

    Args:
        df: summary DataFrame for the chosen type.
        is_full_joint: full-joint PCA has no MMD values.

    Returns:
        (pivot_table, models, dataset_pairs).
    """
    if is_full_joint:
        # Full-joint PCA has no MMD; return empty data
        models = df["model_name"].unique()
        datasets = ["all_datasets"]
        pivot_data = pd.DataFrame(
            np.nan,
            index=models,
            columns=datasets
        )
        # Fill full-joint PCA variance in place of MMD
        for _, row in df.iterrows():
            pivot_data.loc[row["model_name"], "all_datasets"] = row["total_var"]
        return pivot_data, models, datasets

    # Process MMD data for mapped/joint PCA
    # Extract dataset pairs and model list
    datasets_pairs = sorted(df["pair"].unique())
    models = sorted(df["model_name"].unique())

    # Build pivot table (rows=models, columns=dataset pairs, values=MMD)
    pivot_data = df.pivot_table(
        index="model_name",
        columns="pair",
        values="mmd",
        fill_value=np.nan
    )

    # Ensure all dataset pairs are columns
    for pair in datasets_pairs:
        if pair not in pivot_data.columns:
            pivot_data[pair] = np.nan

    # Reorder columns by the sorted list
    pivot_data = pivot_data[datasets_pairs]
    return pivot_data, models, datasets_pairs


def plot_mmd_heatmap(data, title, save_path, is_full_joint=False, dpi=600):
    """
    Plot the MMD heatmap.

    Args:
        data: pivot table.
        title: heatmap title.
        save_path: output path.
        is_full_joint: show variance instead of MMD for full-joint PCA.
    """
    # 1. Adjust figure width for the MMD heatmap under full-joint PCA
    figsize = (14, 9) if not is_full_joint else (6, 8)
    plt.figure(figsize=figsize)

    # Define color maps (variance for full-joint PCA, cool tones for MMD)
    cmap = get_cmap("sequential_pos") if is_full_joint else get_cmap("diverging")
    vmin = 0 if is_full_joint else data.min().min() if not np.isnan(data.min().min()) else 0
    vmax = data.max().max() if not np.isnan(data.max().max()) else 1

# 2. Plot heatmap with fewer decimals and smaller annotation font
    ax = sns.heatmap(
        data,
        annot=True,
        fmt=".2f" if not is_full_joint else ".2%",  # 关键：MMD从4位小数→2位，减少文字长度
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        cbar_kws={
            "label": "MMD2 Value" if not is_full_joint else "Total Explained Variance Ratio",
            "shrink": 0.8
        },
        linewidths=0.5,
        linecolor="white",
        annot_kws={"size": 8},  # 关键：缩小注释字体，避免压盖（可根据需要调整为7/9）
    )

    # Set title and labels
    plt.title(title, fontsize=14, pad=20)
    plt.xlabel("Dataset Pair" if not is_full_joint else "Dataset", fontsize=11)  # 微调标签字体大小
    plt.ylabel("Model", fontsize=11)

    # 3. Reduce label rotation and adjust alignment to avoid overlap
    plt.xticks(rotation=30, ha="right", fontsize=9)  # 旋转角度从45→30，字体缩小
    plt.yticks(rotation=0, fontsize=9)

    # Adjust layout and save
    plt.tight_layout()
    save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    # Create heatmap output directory
    os.makedirs(HEATMAP_SAVE_DIR, exist_ok=True)

    # Load summary data
    df_mapped, df_joint, df_full_joint = load_and_process_summary()

    # 1. Plot MMD heatmap for mapped PCA
    mapped_data, mapped_models, mapped_pairs = prepare_mmd_heatmap_data(df_mapped)
    plot_mmd_heatmap(
        mapped_data,
        title="MMD2 Value Heatmap for Model-Dataset Pairs in Mapped PCA Space",
        save_path=os.path.join(HEATMAP_SAVE_DIR, "mapped_pca_mmd_heatmap.png"),
        is_full_joint=False,
        dpi=config.DPI
    )

    # 2. Plot MMD heatmap for Joint PCA
    joint_data, joint_models, joint_pairs = prepare_mmd_heatmap_data(df_joint)
    plot_mmd_heatmap(
        joint_data,
        title="MMD2 Value Heatmap for Model-Dataset Pairs in Joint PCA Space",
        save_path=os.path.join(HEATMAP_SAVE_DIR, "joint_pca_mmd_heatmap.png"),
        is_full_joint=False,
        dpi=config.DPI
    )

    # 3. Plot variance heatmap for Full Joint PCA (no MMD, shows total explained variance)
    full_joint_data, full_joint_models, full_joint_ds = prepare_mmd_heatmap_data(
        df_full_joint, is_full_joint=True)
    plot_mmd_heatmap(
        full_joint_data,
        title="Total Explained Variance Ratio Heatmap for Models in Full Dataset Joint PCA",
        save_path=os.path.join(HEATMAP_SAVE_DIR, "full_joint_pca_variance_heatmap.png"),
        is_full_joint=True,
        dpi=config.DPI
    )

    print("Done: heatmaps saved.")
    print(f"📁 热力图保存路径：{HEATMAP_SAVE_DIR}")
    print(f"   - 映射PCA MMD热力图：mapped_pca_mmd_heatmap.png")
    print(f"   - 联合PCA MMD热力图：joint_pca_mmd_heatmap.png")
    print(f"   - 全联合PCA 方差热力图：full_joint_pca_variance_heatmap.png")