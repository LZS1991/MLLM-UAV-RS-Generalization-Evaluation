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

# ===================== 1. Load and preprocess layer-depth data =====================
# Data paths (same as the Fisher figure)
paper_data_path = PAPER_DATA_DIR
csv_file_path = os.path.join(paper_data_path, 'fig8_layer_depth_effect_analysis.csv')

# Read raw data
df = pd.read_csv(csv_file_path)

# Drop rows with empty stage or metric
df = df.dropna(subset=['stage', 'knn_acc', 'nmi'])

# Aggregate by stage and model, averaging metrics across datasets
grouped_stats = df.groupby(['stage', 'model_name']).agg({
    'knn_acc': 'mean',
    'nmi': 'mean'
}).reset_index()

# Map stage to relative indices 1 to 4
# Within each model, sort stages ascending and assign 1 to 4
grouped_stats = grouped_stats.sort_values(['model_name', 'stage']).reset_index(drop=True)
grouped_stats['stage'] = grouped_stats.groupby('model_name').cumcount() + 1

# Get all models in fixed order
all_models = sorted(grouped_stats['model_name'].unique())
n_models = len(all_models)

# Color scheme: extended palette for 30+ models
colors = get_colors(n_models)

# ===================== 2. Line-plot function (Fisher-figure structure) =====================
def plot_layer_metric(metric_name, value_col, save_path):
    # Font settings for publication
    plt.rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # Create figure with the previous size
    fig, ax = plt.subplots(figsize=(18, 8), dpi=600)

    # Plot the corresponding line per model
    for model_idx, model in enumerate(all_models):
        # Extract stage and metric values for the current model (1 to 4)
        model_data = grouped_stats[grouped_stats['model_name'] == model].sort_values('stage')
        stage_values = model_data['stage'].values
        metric_values = model_data[value_col].values

        # Plot lines with markers
        ax.plot(
            stage_values,
            metric_values,
            marker='o',
            markersize=5,
            linewidth=1.8,
            label=model,
            color=colors[model_idx],
            alpha=0.9,
            zorder=3
        )

    # Figure settings (English labels)
    ax.set_xlabel('Normalized Layer Stage (1=Shallow, 4=Deep)', fontsize=14, fontweight='bold')
    ax.set_ylabel(f'{metric_name} Mean Value', fontsize=14, fontweight='bold', color='#333333')
    ax.set_title(f'{metric_name} Variation with Normalized Network Layer Depth by Model',
                 fontsize=16, fontweight='bold', pad=20)

    # Fix x ticks to 1, 2, 3, 4
    ax.set_xticks([1, 2, 3, 4])
    ax.tick_params(axis='x', labelsize=10)

    # Legend settings (one column on the right)
    ax.legend(
        title='Model',
        title_fontsize=11,
        fontsize=8,
        loc='upper left',
        ncol=1,
        framealpha=0.9,
        bbox_to_anchor=(1.02, 1)
    )

    # Horizontal grid only
    ax.grid(axis='y', linestyle='--', alpha=0.5, zorder=0)
    ax.set_axisbelow(True)  # 网格线置于折线下方

    # Adjust layout to avoid label clipping
    plt.tight_layout()

    # Ensure the output directory exists and save the figure
    os.makedirs('./result', exist_ok=True)
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"✅ {metric_name} 层深度变化折线图已保存至: {save_path}")

# ===================== 3. Generate two line charts =====================
plot_layer_metric(
    'kNN Accuracy',
    'knn_acc',
    './result/knn_acc_layer_depth_by_model.png'
)

plot_layer_metric(
    'NMI (Normalized Mutual Information)',
    'nmi',
    './result/nmi_layer_depth_by_model.png'
)

print("\n🎉 单模型层深度分析折线图全部生成完成！")