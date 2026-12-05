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

from utils import abbrev
from utils.config import Config
from utils.palette import get_colors

config = Config()
# ===================== 1. Model group mapping =====================
group_mapping = config.GROUP_MAPPING


# ===================== 2. Load and preprocess kNN data =====================
# Paper table data path
paper_data_path = PAPER_DATA_DIR
csv_file_path = os.path.join(paper_data_path, 'T13_kNN_metrics_summary.csv')

# Read CSV file with header
df = pd.read_csv(csv_file_path)

# Filter data for k = 5 and drop nulls
df_k5 = df[df['k'] == 5].copy().dropna(subset=['Dataset'])

# Apply abbreviation mapping
df_k5['Model_Abbrev'] = df_k5['Model'].map(abbrev.MODEL_ABBREV_CONFIG).fillna(df_k5['Model'])
df_k5['Dataset_Abbrev'] = df_k5['Dataset'].map(abbrev.DATASET_CONFIG).fillna(df_k5['Dataset'])
df_k5['model_group'] = df_k5['Model'].map(group_mapping)

# Drop models not mapped to any group
df_k5 = df_k5.dropna(subset=['model_group'])

if df_k5.empty:
    raise ValueError("Error: no data after filtering k=5 and mapping model_group; check CSV or mapping.")

# Aggregate by dataset abbreviation and model group
grouped_stats = df_k5.groupby(['Dataset_Abbrev', 'model_group']).agg({
    'Top1_mean': 'mean'
}).reset_index()

# ===================== 3. Prepare plotting data =====================
all_datasets = sorted(grouped_stats['Dataset_Abbrev'].unique())
all_groups = sorted(grouped_stats['model_group'].unique())

n_datasets = len(all_datasets)
n_groups = len(all_groups)
bar_width = 0.8 / n_groups

# Color scheme (journal palette)
colors = get_colors(n_groups)

# ===================== 4. Save plotting data in wide format =====================
os.makedirs('./result', exist_ok=True)
csv_save_path = './result/knn_top1_k5_grouped_by_dataset_abbrev.csv'

pivot_table = grouped_stats.pivot(
    index='Dataset_Abbrev', columns='model_group', values='Top1_mean'
).reindex(index=all_datasets, columns=all_groups)

pivot_table.round(2).to_csv(csv_save_path, encoding='utf-8-sig', index_label='Dataset')
print(f"✅ 宽格式绘图数据已保存至: {csv_save_path}")

# ===================== 5. Plot grouped bar chart =====================
def plot_knn_top1_by_dataset(save_path):
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig_width = max(14, n_datasets * 1.5)
    fig, ax = plt.subplots(figsize=(fig_width, 8), dpi=600)
    x = np.arange(n_datasets)

    for group_idx, group in enumerate(all_groups):
        bar_x = x - (n_groups - 1) * bar_width / 2 + group_idx * bar_width
        group_data = grouped_stats[grouped_stats['model_group'] == group].set_index('Dataset_Abbrev')
        mean_values = group_data.reindex(all_datasets)['Top1_mean'].fillna(0).values

        ax.bar(
            bar_x, mean_values, width=bar_width, label=group,
            color=colors[group_idx], alpha=0.85, edgecolor=colors[group_idx],
            linewidth=0.8, zorder=3
        )

    ax.set_xlabel('Dataset', fontsize=14, fontweight='bold')
    ax.set_ylabel('Top-1 Accuracy (k=5) / %', fontsize=14, fontweight='bold', color='#333333')
    ax.set_title('kNN Top-1 Accuracy (k=5) Comparison by Dataset and Model Group',
                 fontsize=16, fontweight='bold', pad=20)

    ax.set_xticks(x)
    ax.set_xticklabels(all_datasets, rotation=35, ha='right', fontsize=10)

    ax.legend(
        title='Model Group', title_fontsize=11, fontsize=9,
        loc='upper center', ncol=n_groups, framealpha=0.9,
        bbox_to_anchor=(0.5, -0.18), columnspacing=1.0, handletextpad=0.4
    )

    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.22)
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"✅ kNN Top-1 (k=5) 按数据集分组对比图（缩写版）已保存至: {save_path}")

# ===================== 6. Generate figures =====================
plot_knn_top1_by_dataset('./result/kNN_Top1_k5_grouped_by_dataset_abbrev.png')
print("\n🎉 kNN按数据集分组柱状图（使用缩写）与数据文件生成完成！")