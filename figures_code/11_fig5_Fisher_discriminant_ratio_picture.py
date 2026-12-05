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

# ===================== 2. Load and preprocess Fisher ratio data =====================
# Data paths
paper_data_path = PAPER_DATA_DIR
csv_file_path = os.path.join(paper_data_path, 'T12_fisher_metrics_summary_all.csv')

# Auto-detect file encoding (including Windows Excel CSV)
def read_csv_auto_encoding(file_path):
    encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
    for enc in encodings:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            print(f"✅ 成功使用编码 [{enc}] 读取Fisher判别比数据")
            return df
        except UnicodeDecodeError:
            continue
    raise Exception("Error: no encoding could read the file; check its format.")

# Read raw data
df = read_csv_auto_encoding(csv_file_path)

# Keep validation rows (split=val_data)
df_val = df[df['Data split'] == 'val_data'].copy()

# Drop rows with empty Dataset
df_val = df_val.dropna(subset=['Dataset'])

# Add a group label for each model
df_val['model_group'] = df_val['Model'].map(group_mapping)

# Aggregate by dataset and model group, averaging Fisher ratios
grouped_stats = df_val.groupby(['Dataset', 'model_group']).agg({
    'Fisher判别比(b/a)': 'mean'
}).reset_index()

# Get all unique groups in fixed x-axis order
all_groups = sorted(grouped_stats['model_group'].unique())
# Get all unique datasets (bars within each group)
all_datasets = sorted(grouped_stats['Dataset'].unique())

n_groups = len(all_groups)    # 分组数量（横轴刻度数）
n_datasets = len(all_datasets)  # 每个分组内的柱子数

# Bar width: group width 0.8 divided by the number of datasets
bar_width = 0.8 / n_datasets

# Color scheme: unique color per dataset, consistent with clustering and kNN figures
colors = get_colors(n_datasets)

# ===================== 3. Plot grouped bar chart =====================
def plot_fisher_ratio(save_path):
    # Font settings for publication
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # Create figure with the previous size
    fig, ax = plt.subplots(figsize=(18, 8), dpi=600)
    x = np.arange(n_groups)  # 分组在横轴上的位置

    # Plot bars per dataset within each group
    for dataset_idx, dataset in enumerate(all_datasets):
        # Compute bar x positions with centered within-group offset
        bar_x = x - (n_datasets - 1) * bar_width / 2 + dataset_idx * bar_width

        # Extract Fisher ratios per group on the current dataset (aligned, missing=0)
        dataset_data = grouped_stats[grouped_stats['Dataset'] == dataset].set_index('model_group')
        mean_values = dataset_data.reindex(all_groups)['Fisher判别比(b/a)'].fillna(0).values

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

    # Figure settings (English labels)
    ax.set_xlabel('Model Group', fontsize=14, fontweight='bold')
    ax.set_ylabel('Fisher Discriminant Ratio (b/a)', fontsize=14, fontweight='bold', color='#333333')
    ax.set_title('Fisher Discriminant Ratio (b/a) Comparison by Model Group and Dataset (Validation Set)',
                 fontsize=16, fontweight='bold', pad=20)

    # X-axis tick label settings
    ax.set_xticks(x)
    ax.set_xticklabels(all_groups, rotation=45, ha='right', fontsize=10)

    # Legend settings (right side, vertical)
    ax.legend(
        title='Dataset',
        title_fontsize=11,
        fontsize=9,
        loc='upper right',
        ncol=1,
        framealpha=0.9,
        bbox_to_anchor=(1, 1)  # 轻微右移，避免超出画布
    )

    # Horizontal grid only
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)  # 网格线置于柱子下方

    # Adjust layout to avoid label clipping
    plt.tight_layout()

    # Save figure
    os.makedirs('./result', exist_ok=True)
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"✅ Fisher判别比分组对比图已保存至: {save_path}")

# ===================== 4. Generate figures =====================
plot_fisher_ratio('./result/Fisher_Discriminant_Ratio_grouped_by_model.png')
print("\n🎉 Fisher判别比分组柱状图生成完成！")