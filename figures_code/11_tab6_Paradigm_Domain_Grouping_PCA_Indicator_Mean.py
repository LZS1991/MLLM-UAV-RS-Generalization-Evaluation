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
from matplotlib import rcParams
from utils.config import Config
from utils.palette import get_colors

config = Config()

# Set CJK font
rcParams['font.sans-serif'] = ['SimHei', 'WenQuanYi Micro Hei']
rcParams['axes.unicode_minus'] = False
rcParams['font.size'] = 14

paper_data_path = PAPER_DATA_DIR

# Parameters for bar width and spacing
# Vertical bar width (0 to 1)
VERTICAL_BAR_WIDTH = 0.5
# Horizontal bar height (0 to 1)
HORIZONTAL_BAR_HEIGHT = 0.3


# First figure: bar chart from file A (color and spacing)
# Read data
file_a = os.path.join(paper_data_path, 'T07_paradigm_domain_pca_mean_a.xlsx')
df_a = pd.read_excel(file_a, sheet_name='Sheet1')

# Create figure
plt.figure(figsize=(6, 6), dpi=config.DPI)

# ===================== Generate distinct colors per bar =====================
# Journal color palette
colors = get_colors(len(df_a['Paradigm x domain']))

# Plot bars with parameterized width and per-bar colors
bars = plt.bar(
    df_a['Paradigm x domain'],
    df_a['R3_mean'],
    color=colors,  # 每个柱子不同颜色
    width=VERTICAL_BAR_WIDTH  # 超参数调节宽度/间距
)

# Set title and axis labels
plt.xlabel('Paradigm × Domain Grouping', fontsize=14)
plt.ylabel(r'Mean $\bar{R}_3$ Value', fontsize=14)

# Rotate x labels to avoid overlap
plt.xticks(rotation=45, ha='right')

# Add value labels above bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.3f}',
             ha='center', va='bottom', fontsize=14)
# Set y-axis range manually
plt.ylim(0, 0.7)

# Adjust layout to avoid label clipping
plt.tight_layout()

# Save figure
save_both(plt, './result/table_6_Paradigm×Domain_Grouping_R3_mean_Bar_Chart_a.png', dpi=config.DPI, bbox_inches='tight')
plt.close()

# Second figure: horizontal bar chart from file B (color and spacing)
# Read data
file_b = os.path.join(paper_data_path, 'T07_paradigm_domain_pca_mean_b.csv')
df_b = pd.read_csv(file_b)

# Sort by R3_mean descending, take top 5, reverse for plotting
top5_models = df_b.sort_values('R3_mean', ascending=False).head(5).iloc[::-1]

# Create figure
plt.figure(figsize=(10, 4), dpi=config.DPI)

# ===================== Horizontal bar colors and height/spacing parameters =====================
# Generate distinct colors for the top-5 models
horiz_colors = get_colors(len(top5_models['model']))

# Plot horizontal bars with parameterized height and per-bar colors
bars = plt.barh(
    top5_models['model'],
    top5_models['R3_mean'],
    color=horiz_colors,  # 每个柱子不同颜色
    height=HORIZONTAL_BAR_HEIGHT  # 超参数调节高度/间距
)

# Set title and axis labels
plt.xlabel(r'$\bar{R}_3$ Value', fontsize=14)
plt.ylabel('Model Name', fontsize=14)

# Add value labels to the right of bars
for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.005, bar.get_y() + bar.get_height()/2.,
             f'{width:.3f}',
             ha='left', va='center', fontsize=14)

# Set x-axis range
plt.xlim(0, 0.7)

# Adjust layout
plt.tight_layout()

# Save figure
save_both(plt, './result/table_6_R3_mean_Top5_Models_Horizontal_Bar_Chart_b.png', dpi=config.DPI, bbox_inches='tight')
plt.close()