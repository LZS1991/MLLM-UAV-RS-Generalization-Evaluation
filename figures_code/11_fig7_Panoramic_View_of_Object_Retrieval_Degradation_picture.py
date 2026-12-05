# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from utils.palette import get_colors

# ===================== 1. Model group mapping =====================
group_mapping = {
    # SS-Discriminative + NaturalScene
    'DINOv3-ViT-Base-lvd1689m': 'SS-Disc(N)',
    'DINOv3-ViT-Large-lvd1689m': 'SS-Disc(N)',
    # SS-Discriminative + RemoteSensing
    'DINOv3-ViT-Large-sat493m': 'SS-Disc(RS)',
    'RSP-RN-50': 'SS-Disc(RS)',
    'RSP-Swin-T': 'SS-Disc(RS)',
    'RSP-VitAEv2-S': 'SS-Disc(RS)',
    # MIM + NaturalScene
    'microsoft-beit-base': 'MIM(N)',
    'microsoft-beit-large': 'MIM(N)',
    'timm-eva02-base': 'MIM(N)',
    'timm-eva02-large': 'MIM(N)',
    'facebook-vit-mae-base': 'MIM(N)',
    'facebook-vit-mae-large': 'MIM(N)',
    # MIM + RemoteSensing
    'SelectiveMAE-ViT-Base-4M': 'MIM(RS)',
    'SelectiveMAE-ViT-Base-13M': 'MIM(RS)',
    'SelectiveMAE-ViT-Large-4M': 'MIM(RS)',
    'SelectiveMAE-ViT-Large-13M': 'MIM(RS)',
    'SatMAEPP_rgb': 'MIM(RS)',
    # Supervised + NaturalScene
    'google-vit-base': 'Sup(N)',
    'google-vit-large': 'Sup(N)',
    'facebook-convnext-base': 'Sup(N)',
    'facebook-convnext-large': 'Sup(N)',
    'microsoft-swinv2-base': 'Sup(N)',
    'microsoft-swinv2-large': 'Sup(N)',
    'timm-deit3_base': 'Sup(N)',
    'timm-deit3_large': 'Sup(N)',
    # Supervised Remote Sensing (Sentinel2 / Aerial)
    'Sentinel2_SwinB_SI_RGB': 'Sup(RS)',
    'Sentinel2_SwinB_MI_RGB': 'Sup(RS)',
    'Aerial_SwinB_SI': 'Sup(Aer)',
    'Aerial_SwinB_MI': 'Sup(Aer)',
    # Special GFM/MTP clusters
    'GFM_SwinB': 'MIM(RS-GFM)',
    'MTP_ViT_B_RVSA': 'Sup(RS-MTP)',
    'MTP_ViT_L_RVSA': 'Sup(RS-MTP)',
}

# ===================== 2. Load and preprocess retrieval data =====================
# Data paths (same as the clustering figure)
paper_data_path = PAPER_DATA_DIR
csv_file_path = os.path.join(paper_data_path, 'T15_retrieval_evaluation_results.csv')

# Read CSV file
df = pd.read_csv(csv_file_path)

# Drop rows with empty Dataset
df = df.dropna(subset=['Dataset'])

# Add a group label for each model
df['model_group'] = df['Model'].map(group_mapping)

# Aggregate by dataset and model group, averaging Recall@1 and mAP
grouped_stats = df.groupby(['Dataset', 'model_group']).agg({
    'Recall@1': 'mean',
    'mAP': 'mean'
}).reset_index()

# Get all groups in fixed x-axis order
all_groups = sorted(grouped_stats['model_group'].unique())
# Get all datasets (bars within each group)
all_datasets = sorted(grouped_stats['Dataset'].unique())

n_groups = len(all_groups)    # 分组数量（横轴刻度数）
n_datasets = len(all_datasets)  # 每个分组内的柱子数

# Bar width: group width 0.8 divided by the number of datasets
bar_width = 0.8 / n_datasets

# Color scheme: one color per dataset
colors = get_colors(n_datasets)

# ===================== 3. Grouped bar-plot function =====================
def plot_retrieval_metric(metric_name, mean_col, save_path):
    # Font settings
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # Create figure
    fig, ax = plt.subplots(figsize=(18, 8), dpi=600)
    x = np.arange(n_groups)  # 分组在横轴上的位置

    # Plot bars per dataset within each group
    for dataset_idx, dataset in enumerate(all_datasets):
        # Compute bar x positions with centered within-group offset
        bar_x = x - (n_datasets - 1) * bar_width / 2 + dataset_idx * bar_width

        # Extract means per group on the current dataset (aligned, missing=0)
        dataset_data = grouped_stats[grouped_stats['Dataset'] == dataset].set_index('model_group')
        mean_values = dataset_data.reindex(all_groups)[mean_col].fillna(0).values

        # Plot bar chart
        ax.bar(
            bar_x,
            mean_values,
            width=bar_width,
            label=dataset,
            color=colors[dataset_idx],
            alpha=0.8,
            edgecolor=colors[dataset_idx],
            linewidth=0.8,
            zorder=3  # 确保柱子在网格线上方
        )

    # Figure settings
    ax.set_xlabel('Model Group', fontsize=14, fontweight='bold')
    ax.set_ylabel(f'{metric_name} Mean Value', fontsize=14, fontweight='bold', color='#333333')
    ax.set_title(f'Comparison of {metric_name} Mean Values Across Datasets by Model Group',
                 fontsize=16, fontweight='bold', pad=20)

    # X-axis tick labels
    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, rotation=45, ha='right', fontsize=10)

    # Legend (grouped by dataset)
    ax.legend(
        title='Dataset',
        title_fontsize=11,
        fontsize=9,
        loc='upper left',
        ncol=2,
        framealpha=0.9
    )

    # Grid settings
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)  # 网格线置于柱子下方

    # Adjust layout
    plt.tight_layout()

    # Ensure the output directory exists
    os.makedirs('./result', exist_ok=True)
    # Save figure
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"✅ {metric_name} 分组对比图已保存至: {save_path}")

# ===================== 4. Generate two retrieval-metric bar charts =====================
plot_retrieval_metric(
    'Recall@1',
    'Recall@1',
    './result/Recall@1_mean_comparison_by_dataset.png'
)

plot_retrieval_metric(
    'mAP (mean Average Precision)',
    'mAP',
    './result/mAP_mean_comparison_by_dataset.png'
)

print("\n🎉 检索评估分组柱状图全部生成完成！")