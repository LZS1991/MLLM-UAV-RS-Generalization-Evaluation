# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import os
import warnings

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.config import Config, PRIMARY
config = Config()

# Suppress irrelevant warnings
warnings.filterwarnings("ignore", category=UserWarning)

plt.rcParams['axes.unicode_minus'] = False
# Use English or default fonts to avoid rendering errors
plt.rcParams["font.family"] = "DejaVu Sans"
# ===================== Configuration =====================
# CKA matrix output directory
CKA_MATRIX_DIR = config.RESULT_DIR + "./results/06_CKA_feature_space_analysis/"
# Summary output path
SAVE_SUMMARY_PATH = os.path.join(CKA_MATRIX_DIR, "03_CKA_mean_across_datasets_for_each_model_summary.csv")
# Bar-chart output path (high-resolution PNG)
SAVE_PLOT_PATH = os.path.join(CKA_MATRIX_DIR, "03_CKA_mean_across_datasets_for_each_model_summary_bar.png")


# ===================== Compute CKA statistics per model =====================
def calculate_cka_stats(cka_matrix: np.ndarray) -> dict:
    """
    Compute mean, standard deviation and minimum from a CKA matrix
    using upper-triangle off-diagonal entries.
    """
    # Extract upper-triangle off-diagonal elements (k=1 excludes diagonal)
    upper_triangle = cka_matrix[np.triu_indices_from(cka_matrix, k=1)]

    # Compute statistics
    mean_cka = round(np.mean(upper_triangle), 4)
    std_cka = round(np.std(upper_triangle), 4)
    min_cka = round(np.min(upper_triangle), 4)

    return {
        "Mean_CKA": mean_cka,
        "Std_CKA": std_cka,
        "Min_CKA": min_cka
    }


# ===================== Bar chart of mean CKA ranking =====================
def plot_cka_mean_rank(df: pd.DataFrame, save_path: str, dpi=600):
    """
    Plot a descending bar chart of mean cross-dataset CKA.
    """
    # Sort by mean descending
    df_sorted = df.sort_values(by="Cross_Dataset_CKA_Mean", ascending=False).reset_index(drop=True)

    # Create a wider figure
    fig, ax = plt.subplots(figsize=(15, 8))  # 更大的画布尺寸

    # Plot bar chart
    bars = ax.bar(
        x=df_sorted["Model"],
        height=df_sorted["Cross_Dataset_CKA_Mean"],
        color=PRIMARY[0],  # 主色调（统一期刊级色板）
        edgecolor="white",
        linewidth=0.8,
        width=0.7  # 减小柱子宽度，增加间距
    )

    # Label each bar with its mean, with dynamic offset
    y_max = df_sorted["Cross_Dataset_CKA_Mean"].max()
    label_offset = y_max * 0.02  # 动态偏移量（基于最大值的2%）
    for bar, value in zip(bars, df_sorted["Cross_Dataset_CKA_Mean"]):
        # Label position: above bar with dynamic offset
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + label_offset,
            f"{value:.4f}",
            ha="left",
            va="bottom",
            fontsize=12,  # 进一步缩小标注字体
            rotation=45,  # 数值水平显示，避免旋转导致的压盖
            color="#333333"
        )

    # English-only labels
    plt.title("Cross-Dataset CKA Mean Ranking (Descending)", fontsize=14, pad=30)
    plt.xlabel("Model Name", fontsize=12, labelpad=15)
    plt.ylabel("Cross-Dataset CKA Mean", fontsize=12, labelpad=15)

    # Adjust y-range to leave room for annotations
    ax.set_ylim(0, y_max * 1.15)  # 顶部留白15%（原10%）

    # Adjust x-label rotation and spacing
    ax.set_xticks(range(len(df_sorted["Model"])))
    ax.set_xticklabels(df_sorted["Model"], rotation=60, ha="right", fontsize=12)

    # Add gridlines without obscuring annotations
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Adjust subplot spacing to avoid clipping
    plt.subplots_adjust(bottom=0.2, top=0.9)

    # Save high-resolution figure with bbox_inches
    save_both(plt, save_path, bbox_inches="tight", dpi=dpi)
    plt.close()


# ===================== Main logic =====================
if __name__ == "__main__":
    # 1. Scan directories for CKA matrix files
    cka_files = [f for f in os.listdir(CKA_MATRIX_DIR)
                 if f.startswith("02_CKA_Matrix_") and f.endswith(".csv")]
    if not cka_files:
        raise FileNotFoundError(f"在 {CKA_MATRIX_DIR} 未找到CKA矩阵CSV文件！")

    # 2. Compute statistics per file
    summary_data = []
    for file in tqdm(cka_files, desc="Computing CKA statistics per model"):
        # Extract model names
        model_name = file.replace("02_CKA_Matrix_", "").replace(".csv", "")
        # Read CKA matrix
        file_path = os.path.join(CKA_MATRIX_DIR, file)
        cka_df = pd.read_csv(file_path, index_col=0)
        cka_matrix = cka_df.values
        # Compute statistics
        stats = calculate_cka_stats(cka_matrix)
        # Save results
        summary_data.append({
            "Model": model_name,
            "Cross_Dataset_CKA_Mean": stats["Mean_CKA"],
            "Cross_Dataset_CKA_Std": stats["Std_CKA"],
            "Cross_Dataset_CKA_Min": stats["Min_CKA"]
        })

    # 3. Save statistics to CSV
    summary_df = pd.DataFrame(summary_data)
    summary_df = summary_df.sort_values(by="Model").reset_index(drop=True)
    summary_df.to_csv(SAVE_SUMMARY_PATH, index=False, encoding="utf-8-sig")
    print(f"\n✅ 统计CSV已保存至：{SAVE_SUMMARY_PATH}")

# 4. Plot and save bar chart
    plot_cka_mean_rank(summary_df, SAVE_PLOT_PATH, config.DPI)
    print(f"✅ 排名柱状图已保存至：{SAVE_PLOT_PATH}")

    # 5. Console preview
    print("\n📌 统计结果预览：")
    print(summary_df.head())