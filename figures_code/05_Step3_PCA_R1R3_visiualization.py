# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import numpy as np
import matplotlib.pyplot as plt
import os

from utils.config import Config, get_colors  # 复用原代码的配置文件与统一色板

config = Config()
# -------------------------- Configuration --------------------------
# Results directory (formerly SAVE_DIR)
PCA_RESULT_DIR = config.RESULT_DIR + "./results/05_Step1_single_dataset_PCA_analysis/"
# Figure output path
PLOT_SAVE_PATH = config.RESULT_DIR + "./results/05_Step3_PCA_visualization/r1_R3_comparison.png"
# Plot configuration
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 兼容英文显示，中文可替换为['SimHei']
FIG_SIZE = (20, 6)  # 画布大小（可适当加宽，适配外部图例）
BAR_WIDTH = 0.2  # 柱子宽度
COLORS = get_colors(6)  # 不同数据集的柱子颜色（统一期刊级色板）


# -------------------------- Core functions --------------------------
def load_pca_metrics(model_key, dataset_name):
    """Load PCA metrics for one model and dataset."""
    metrics_path = os.path.join(PCA_RESULT_DIR, f"{model_key}_{dataset_name}_metrics.npy")
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"指标文件不存在：{metrics_path}")
    # Load dictionary saved by numpy
    pca_metrics = np.load(metrics_path, allow_pickle=True).item()
    return pca_metrics


def collect_r1_R3():
    """Collect r1 and R3 for all models and datasets."""
    config = Config()
    # Initialize storage: {model: {dataset: (r1, R3)}}
    metrics_dict = {}

    # Iterate over all models and datasets
    for model_key in config.VFM_MODELS.keys():
        metrics_dict[model_key] = {}
        for dataset_name in config.CLS_IMAGE_NAMES:
            try:
                pca_metrics = load_pca_metrics(model_key, dataset_name)
                r1 = pca_metrics["r1"]
                R3 = pca_metrics["R3"]  # 对应原代码的前3维累积贡献率
                metrics_dict[model_key][dataset_name] = (r1, R3)
            except Exception as e:
                print(f"警告：加载{model_key}-{dataset_name}失败: {e}")
                metrics_dict[model_key][dataset_name] = (np.nan, np.nan)

    return metrics_dict, config.CLS_IMAGE_NAMES, list(config.VFM_MODELS.keys())


def plot_r1_R3_comparison(metrics_dict, dataset_names, model_names, dpi):
    """Plot grouped r1 and R3 comparisons with an external legend and adaptive y-axis."""
    # Check that dataset count does not exceed color count
    if len(dataset_names) > len(COLORS):
        raise ValueError(f"数据集数量({len(dataset_names)})超过预设颜色数量({len(COLORS)})，请扩展COLORS列表")

    # Create figure and axes (wider for external legend)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_SIZE)

    # Compute x positions: one bar group per model with spacing
    x_base = np.arange(len(model_names))
    gap = BAR_WIDTH * len(dataset_names) + 0.1  # 模型间的间隔

    # Plot the corresponding bars per dataset
    for idx, dataset in enumerate(dataset_names):
        # Extract r1 and R3 for all models on the current dataset
        r1_vals = [metrics_dict[model][dataset][0] for model in model_names]
        R3_vals = [metrics_dict[model][dataset][1] for model in model_names]

        # Compute bar x positions for the current dataset
        x_pos = x_base + (idx - len(dataset_names) / 2 + 0.5) * BAR_WIDTH

        # Plot r1 panel
        ax1.bar(x_pos, r1_vals, width=BAR_WIDTH, label=dataset,
                color=COLORS[idx], alpha=0.8, edgecolor='white', linewidth=0.5)
        # Plot R3 panel
        ax2.bar(x_pos, R3_vals, width=BAR_WIDTH, label=dataset,
                color=COLORS[idx], alpha=0.8, edgecolor='white', linewidth=0.5)

    # -------------------------- Panel formatting --------------------------
    # Shared configuration function
    def format_ax(ax, title, y_label):
        ax.set_title(title, fontsize=14, pad=15)
        ax.set_xlabel("Model Name", fontsize=12, labelpad=10)
        ax.set_ylabel(y_label, fontsize=12, labelpad=10)
        ax.set_xticks(x_base)
        ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')

        # Adaptive y-axis with 15% top padding
        y_min, y_max = ax.get_ylim()
        ax.set_ylim(0, y_max * 1.15)  # 从原10%调整为15%，预留更多顶部空间

        # Legend outside the right side of the axes
        ax.legend(
            title="Dataset",
            fontsize=10,
            title_fontsize=11,
            loc='upper left',  # 图例锚点位置
            bbox_to_anchor=(1.02, 1),  # 图例偏移至子图右侧外部
            frameon=True,  # 显示图例边框
            fancybox=True,  # 圆角边框
            shadow=False,  # 关闭阴影
            borderaxespad=0,  # 消除图例与子图的间距
            borderpad=0.5  # 图例内部边距，更紧凑
        )

    # Left panel (r1) settings
    format_ax(ax1, "PC1 Variance Contribution Rate (r1)", "r1 Value")
    # Right panel (R3) settings
    format_ax(ax2, "Top 3 PCs Cumulative Variance Contribution Rate (R3)", "R3 Value")

    # Apply tight_layout, then adjust right margin
    plt.tight_layout()
    plt.subplots_adjust(right=0.88)  # 右侧预留12%空间给外部图例

    # Save figure
    save_both(plt, PLOT_SAVE_PATH, dpi=dpi, bbox_inches='tight')
    plt.close()
    print(f"✅ 对比图已保存至：{PLOT_SAVE_PATH}")


# -------------------------- Main pipeline --------------------------
if __name__ == "__main__":
    # 1. Collect data
    print("Collecting r1 and R3 metrics...")
    metrics_dict, dataset_names, model_names = collect_r1_R3()

    # 2. Plot comparison chart
    print("Plotting grouped comparison...")
    plot_r1_R3_comparison(metrics_dict, dataset_names, model_names, config.DPI)

    # 3. Print summary statistics
    print("\n📈 数据统计完成：")
    print(f"   - 模型数量：{len(model_names)}")
    print(f"   - 数据集数量：{len(dataset_names)}")
    print(f"   - 结果文件目录：{PCA_RESULT_DIR}")