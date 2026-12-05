# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import os.path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from utils.config import Config
from utils.palette import get_colors

# Configure CJK font
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

config = Config()

paper_data_path = PAPER_DATA_DIR

# Read data
df = pd.read_excel(os.path.join(paper_data_path, 'T07_paradigm_domain_pca_mean_a.xlsx'))

# Extract core metrics
x = df['MMD2_mean']
y = df['R3_mean']
labels = df['Paradigm x domain']  # 点标签：模型名称

# Assign a unique color to each data point
colors = get_colors(len(df), name="primary")

# Plot scatter
plt.figure(figsize=(10, 7), dpi=config.DPI)
scatter = plt.scatter(x, y, c=colors, s=200, alpha=0.8, edgecolors='black')

# Label each point with its model name (right side, slight offset)
x_offset = x.max() * 0.02  # 横向偏移量，按数据范围自适应
y_offset = y.max() * 0.04
for xi, yi, label in zip(x, y, labels):
    plt.text(
        xi, yi - y_offset, label,
        fontsize=14,
        va='center',
        ha='center',
        alpha=0.9
    )

# Figure annotations
plt.xlabel('MMD_mean', fontsize=14)
plt.ylabel('R3_mean', fontsize=14)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.title('Double Index Scatter of MMD_mean vs R3_mean', fontsize=14, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.6)

# Add model-name legend
plt.legend(handles=scatter.legend_elements()[0], labels=df['Paradigm x domain'].tolist(),
           bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)

# Start both axes at 0
# X-axis: lower bound 0, upper bound max*1.22 to clear labels
plt.xlim(left=200, right=x.max() * 1.05)
# Y-axis: lower bound 0, upper bound 1.1*max
plt.ylim(bottom=0.15, top=y.max() * 1.05)

# Save and show figure
plt.tight_layout()
save_both(plt, './result/fig3_Double_index_scatter_plot_of_MMD2_and_R3.png', dpi=config.DPI, bbox_inches='tight')
plt.close()