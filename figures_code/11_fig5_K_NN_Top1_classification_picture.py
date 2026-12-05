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
    # Supervised Remote Sensing
    'Sentinel2_SwinB_SI_RGB': 'Sup(RS)',
    'Sentinel2_SwinB_MI_RGB': 'Sup(RS)',
    'Aerial_SwinB_SI': 'Sup(Aer)',
    'Aerial_SwinB_MI': 'Sup(Aer)',
    # Special GFM/MTP clusters
    'GFM_SwinB': 'MIM(RS-GFM)',
    'MTP_ViT_B_RVSA': 'Sup(RS-MTP)',
    'MTP_ViT_L_RVSA': 'Sup(RS-MTP)',
}

# ===================== 2. Load and preprocess kNN data =====================
# Data paths
paper_data_path = PAPER_DATA_DIR
csv_file_path = os.path.join(paper_data_path, 'T12_kNN_metrics_summary.csv')

# Read CSV file
df = pd.read_csv(csv_file_path)

# Filter data for k = 5
df_k5 = df[df['k'] == 5].copy()

# Drop rows with empty Dataset
df_k5 = df_k5.dropna(subset=['Dataset'])

# Add a group label for each model
df_k5['model_group'] = df_k5['Model'].map(group_mapping)

# Aggregate by dataset and model group, averaging Top1_mean
grouped_stats = df_k5.groupby(['Dataset', 'model_group']).agg({
    'Top1_mean': 'mean'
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

# Save wide-format plotting data (rows=groups, columns=datasets)
os.makedirs('./result', exist_ok=True)
csv_save_path = './result/knn_top1_k5_grouped_data.csv'

# Convert to wide table (rows=model_group, columns=datasets, values=Top1 mean)
pivot_table = grouped_stats.pivot(
    index='model_group',
    columns='Dataset',
    values='Top1_mean'
)
# Align rows and columns to the figure order
pivot_table = pivot_table.reindex(index=all_groups, columns=all_datasets)
# Round to two decimals and save CSV with model_group as first column
pivot_table.round(2).to_csv(csv_save_path, encoding='utf-8-sig', index_label='model_group')
print(f"✅ 宽格式绘图数据已保存至: {csv_save_path}")

# ===================== 3. Plot grouped bar chart =====================
def plot_knn_top1(save_path):
    # Font settings
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(18, 8), dpi=600)
    x = np.arange(n_groups)  # 分组在横轴上的位置

    # Plot bars per dataset within each group
    for dataset_idx, dataset in enumerate(all_datasets):
        # Compute bar x positions with within-group offset
        bar_x = x - (n_datasets - 1) * bar_width / 2 + dataset_idx * bar_width

        # Extract means per group on the current dataset (aligned, missing=0)
        dataset_data = grouped_stats[grouped_stats['Dataset'] == dataset].set_index('model_group')
        mean_values = dataset_data.reindex(all_groups)['Top1_mean'].fillna(0).values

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
            zorder=3
        )

    # Figure settings
    ax.set_xlabel('Model Group', fontsize=14, fontweight='bold')
    ax.set_ylabel('Top-1 Accuracy (k=5) / %', fontsize=14, fontweight='bold', color='#333333')
    ax.set_title('Top-1 Accuracy (k=5) Comparison by Model Group and Dataset',
                 fontsize=16, fontweight='bold', pad=20)

    # X-axis tick labels
    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, rotation=45, ha='right', fontsize=10)

    # Legend (right side)
    ax.legend(
        title='Dataset',
        title_fontsize=11,
        fontsize=9,
        loc='upper right',
        ncol=1,
        framealpha=0.9,
        bbox_to_anchor=(1, 1)
    )

    # Grid settings
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)

    # Adjust layout
    plt.tight_layout()

    # Save figure
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"✅ kNN Top-1 (k=5) 分组对比图已保存至: {save_path}")

# ===================== 4. Generate figures =====================
plot_knn_top1('./result/kNN_Top1_k5_grouped_by_model.png')
print("\n🎉 kNN分组柱状图与数据文件生成完成！")