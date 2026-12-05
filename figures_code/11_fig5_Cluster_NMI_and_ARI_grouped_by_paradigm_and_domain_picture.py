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

# ===================== 1. Define group_mapping (from your provided code) =====================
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

# ===================== 2. Read and preprocess data =====================
# Read xlsx dataset
paper_data_path = PAPER_DATA_DIR
xlsx_file_path = os.path.join(paper_data_path, 'T12_clustering_metrics_results_new.csv')
df = pd.read_excel(xlsx_file_path)

# Filter out invalid rows with empty Dataset
df = df.dropna(subset=['Dataset'])

# Add group label for each model based on group_mapping
df['model_group'] = df['Model'].map(group_mapping)

# Aggregate by "Dataset + group" dimensions, only keep mean (standard deviation no longer used)
grouped_stats = df.groupby(['Dataset', 'model_group']).agg({
    'NMI_均值': 'mean',
    'ARI_均值': 'mean',
    'Silhouette_均值': 'mean'
}).reset_index()

# Get all unique groups (fixed order as x-axis)
all_groups = sorted(grouped_stats['model_group'].unique())
# Get all unique datasets (bars under each group)
all_datasets = sorted(grouped_stats['Dataset'].unique())
# Number of groups (length of x-axis)
n_groups = len(all_groups)
# Number of datasets (number of bars per group)
n_datasets = len(all_datasets)
# Bar width (divided equally by number of datasets to avoid overlap within groups)
bar_width = 0.8 / n_datasets

# Define color scheme (unique color for each dataset, unified journal-level palette)
colors = get_colors(n_datasets)


# ===================== 3. Reconstruct visualization plotting function (remove std, switch x-axis) =====================
def plot_grouped_metric(metric_name, mean_col, save_path):
    # Solve Chinese display problem (retained for potential fallback, no impact on English text)
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # Create canvas
    fig, ax = plt.subplots(figsize=(18, 8), dpi=600)
    x = np.arange(n_groups)  # X-axis positions for model groups

    # Iterate over each dataset and plot corresponding bars under each group
    for dataset_idx, dataset in enumerate(all_datasets):
        # Calculate X-axis position for current dataset bars (offset within each group)
        bar_x = x - (n_datasets - 1) * bar_width / 2 + dataset_idx * bar_width

        # Extract mean values of current dataset across groups (align with group order, fill 0 for missing data)
        dataset_data = grouped_stats[grouped_stats['Dataset'] == dataset].set_index('model_group')
        mean_values = dataset_data.reindex(all_groups)[mean_col].fillna(0).values

        # Plot bar chart (only mean, no standard deviation)
        bars = ax.bar(
            bar_x,
            mean_values,
            width=bar_width,
            label=dataset,
            color=colors[dataset_idx],
            alpha=0.8,
            edgecolor=colors[dataset_idx],
            linewidth=0.8,
            zorder=3  # Make bars above grid lines
        )

    # Basic chart settings
    ax.set_xlabel('Model Group (model_group)', fontsize=14, fontweight='bold')
    ax.set_ylabel(f'{metric_name} Mean Value', fontsize=14, fontweight='bold', color='#333333')
    ax.set_title(f'Comparison of {metric_name} Mean Values Across Datasets by Model Group',
                 fontsize=16, fontweight='bold', pad=20)

    # X-axis label settings (model groups)
    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, rotation=45, ha='right', fontsize=10)

    # Legend (classified by dataset)
    ax.legend(
        title='Dataset',
        title_fontsize=11,
        fontsize=9,
        loc='upper left',
        ncol=2,
        framealpha=0.9
    )

    # Grid line settings (enhance readability)
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)  # Grid lines under bars

    # Auto adjust layout (prevent label truncation)
    plt.tight_layout()

    # Save image
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"✅ {metric_name} group comparison chart saved to: {save_path}")


# ===================== 4. Generate 3 visualization charts =====================
plot_grouped_metric('NMI (Normalized Mutual Information)', 'NMI_均值',
                    './result/NMI_mean_comparison_by_dataset.png')
plot_grouped_metric('ARI (Adjusted Rand Index)', 'ARI_均值',
                    './result/ARI_mean_comparison_by_dataset.png')
plot_grouped_metric('Silhouette Coefficient', 'Silhouette_均值',
                    './result/Silhouette_mean_comparison_by_dataset.png')

print("\n🎉 All charts generated successfully!")