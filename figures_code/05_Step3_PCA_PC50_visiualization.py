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
from utils.config import Config, get_colors
from tqdm import tqdm

# -------------------------- Basic configuration --------------------------
config = Config()
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
PCA_RESULT_DIR = config.RESULT_DIR + "./results/05_Step1_single_dataset_PCA_analysis/"  # Step1结果路径
SAVE_DIR = config.RESULT_DIR + "./results/05_Step3_PCA_visualization/"
os.makedirs(SAVE_DIR, exist_ok=True)
TOP_N_PC = 50  # 固定绘制前50个PC


# -------------------------- Core plotting function (legend spacing) --------------------------
def plot_scree_comparison(all_pca_results, dataset_names, model_names, save_dir, dpi=600):
    """
    Plot PCA variance ratios for multiple models on one dataset.
    x: PC index (1-50); y: variance ratio (log scale).
    """
    # Extend the color list, cycling when needed
    colors = get_colors(len(model_names))

    # Plot and save each dataset separately
    for ds_idx, ds_name in enumerate(dataset_names):
        # Create a separate figure per dataset (height 7.0)
        fig, ax = plt.subplots(
            figsize=(12, 7.0),
            squeeze=False
        )
        ax = ax.flatten()[0]  # 扁平化轴对象

        # Plot all model curves for the current dataset
        for i, m_name in enumerate(model_names):
            ratios = all_pca_results[m_name][ds_name]['explained_variance_ratio_']
            ratios = np.pad(ratios, (0, max(0, TOP_N_PC - len(ratios))))[:TOP_N_PC]

            ax.plot(
                range(1, TOP_N_PC + 1),
                ratios,
                marker='o',
                markersize=2.5,
                linewidth=1.8,
                color=colors[i % len(colors)],
                label=m_name
            )

        # Panel style settings
        ax.set_xlabel('PC Number', fontsize=12, fontweight='bold')
        ax.set_ylabel('Explained Variance Ratio', fontsize=12, fontweight='bold')
        ax.set_title(f'{ds_name} - Top {TOP_N_PC} PCs Variance Contribution', fontsize=13, pad=12)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(0, TOP_N_PC + 1)

        # -------------------------- Legend placed near the bottom --------------------------
        # Get legend handles and labels
        handles, labels = ax.get_legend_handles_labels()

        # 1. Raise the legend anchor from y=0.02 to 0.06
        # 2. Tighten legend padding
        fig.legend(
            handles,
            labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 0.06),  # 关键：y值越大，图例越靠上
            ncol=5,
            fontsize=8,
            frameon=True,
            edgecolor='lightgray',
            borderpad=0.5,  # 图例内部边距从0.8→0.5，更紧凑
            columnspacing=1.0,  # 列间距从1.2→1.0
            handletextpad=0.4  # 图标与文字间距从0.5→0.4
        )

        # 3. Reduce bottom margin from 0.22 to 0.16
        fig.tight_layout(rect=[0, 0.16, 1, 0.97])

        # Save figure for the current dataset
        save_path = os.path.join(save_dir, f"{ds_name}_multi_model_pca_variance_top{TOP_N_PC}PC.png")
        save_both(plt, save_path, dpi=dpi, bbox_inches='tight')
        plt.close()
        print(f"✅ 图表已保存：{save_path}")


# -------------------------- Load PCA results (compatible with Step1) --------------------------
def load_pca_results(model_names, dataset_names, result_dir):
    all_pca_results = {}
    for m_name in tqdm(model_names, desc="Loading PCA Results"):
        all_pca_results[m_name] = {}
        for ds_name in dataset_names:
            file_path = os.path.join(result_dir, f"{m_name}_{ds_name}_metrics.npy")
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"缺失文件：{file_path}")
            all_pca_results[m_name][ds_name] = np.load(file_path, allow_pickle=True).item()
    return all_pca_results


# -------------------------- Main pipeline --------------------------
if __name__ == "__main__":
    model_names = list(config.VFM_MODELS.keys())
    dataset_names = config.CLS_IMAGE_NAMES

    pca_data = load_pca_results(model_names, dataset_names, PCA_RESULT_DIR)
    plot_scree_comparison(
        all_pca_results=pca_data,
        dataset_names=dataset_names,
        model_names=model_names,
        save_dir=SAVE_DIR,
        dpi=config.DPI
    )
    print("\n🎉 多模型PCA方差贡献率折线图绘制完成！")
    print(f"📌 每个数据集单独保存，图例已优化至贴近图表底部")