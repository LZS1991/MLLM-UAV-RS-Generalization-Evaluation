# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import fft
from PIL import Image
from tqdm import tqdm
from utils.config import Config, DOMAIN_COLORS  # 复用你的项目配置与统一色板

# ============================================================
# Configuration and utilities
# ============================================================
config = Config()
IMAGE_SIZE = 224  # 统一图像大小，避免分辨率差异影响频率分析
LOW_FREQ_RATIO = 0.5  # 低频区域占比（中心50%区域，可调整）


def sample_images(dataset_path, num_samples=500):
    """
    Randomly sample a fixed number of images from a dataset.

    Args:
        dataset_path: dataset root; subfolders are classes.
        num_samples: number of images to sample.

    Returns:
        List of sampled image paths.
    """
    all_image_paths = []
    # Iterate over all category folders
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')):
                all_image_paths.append(os.path.join(root, file))

    # Random sampling
    if len(all_image_paths) < num_samples:
        print(f"警告：数据集 {dataset_path} 只有 {len(all_image_paths)} 张图像，少于指定的 {num_samples} 张")
        return all_image_paths

    np.random.seed(42)  # 固定随机种子保证可复现
    sampled_indices = np.random.choice(len(all_image_paths), num_samples, replace=False)
    return [all_image_paths[i] for i in sampled_indices]


def load_and_preprocess(img_path, target_size=IMAGE_SIZE):
    """
    Load and preprocess an image: grayscale, resize, normalize.
    """
    try:
        img = Image.open(img_path).convert('RGB')
        img = img.resize((target_size, target_size), Image.Resampling.LANCZOS)
        img_array = np.array(img).astype(np.float32) / 255.0
        # Convert to grayscale (weighted average)
        gray_img = 0.299 * img_array[:, :, 0] + 0.587 * img_array[:, :, 1] + 0.114 * img_array[:, :, 2]
        return gray_img
    except Exception as e:
        print(f"加载图像失败 {img_path}: {str(e)}")
        return None


# ============================================================
# Core frequency-spectrum analysis
# ============================================================
def calculate_low_frequency_ratio(img, low_freq_ratio=LOW_FREQ_RATIO):
    """
    Compute the low-frequency energy ratio of one image.

    Args:
        img: grayscale image array (H, W).
        low_freq_ratio: fraction of the central region.

    Returns:
        Low-frequency energy ratio.
    """
    # 2D FFT
    f_transform = fft.fft2(img)
    f_shift = fft.fftshift(f_transform)  # 将低频移到中心
    magnitude = np.abs(f_shift)  # 取幅度谱

    # Compute central low-frequency region
    h, w = magnitude.shape
    half_h, half_w = h // 2, w // 2
    half_size = int(min(h, w) * low_freq_ratio / 2)

    # Extract central low-frequency region
    center_region = magnitude[
        half_h - half_size: half_h + half_size,
        half_w - half_size: half_w + half_size
    ]

    # Compute energy ratio
    total_energy = magnitude.sum()
    low_freq_energy = center_region.sum()

    return low_freq_energy / total_energy if total_energy > 0 else 0.0


def analyze_dataset_frequency(dataset_name, dataset_path, dataset_type, num_samples=500):
    """
    分析单个数据集的频率谱特征
    Args:
        dataset_name: 数据集名称
        dataset_path: 数据集路径
        dataset_type: 数据集类型 ('RS' 遥感 / 'Natural' 自然场景)
        num_samples: 采样数量
    Returns:
        stats: 包含统计指标的字典
        all_ratios: 所有样本的低频占比列表
    """
    print(f"\n正在分析 {dataset_type} 数据集: {dataset_name}")
    image_paths = sample_images(dataset_path, num_samples)

    all_ratios = []
    for img_path in tqdm(image_paths, desc=f"处理 {dataset_name}", leave=False):
        img = load_and_preprocess(img_path)
        if img is not None:
            ratio = calculate_low_frequency_ratio(img)
            all_ratios.append(ratio)

    # Compute statistics
    stats = {
        'dataset_name': dataset_name,
        'dataset_type': dataset_type,
        'sample_count': len(all_ratios),
        'mean_low_freq_ratio': np.mean(all_ratios),
        'std_low_freq_ratio': np.std(all_ratios),
        'median_low_freq_ratio': np.median(all_ratios),
        'min_low_freq_ratio': np.min(all_ratios),
        'max_low_freq_ratio': np.max(all_ratios),
        '25th_percentile': np.percentile(all_ratios, 25),
        '75th_percentile': np.percentile(all_ratios, 75)
    }

    # Print single-dataset results
    print(f"{dataset_name} ({dataset_type}):")
    print(f"  样本数: {len(all_ratios)}")
    print(f"  平均低频占比: {stats['mean_low_freq_ratio']:.3f} ± {stats['std_low_freq_ratio']:.3f}")
    print(f"  中位数低频占比: {stats['median_low_freq_ratio']:.3f}")

    return stats, all_ratios


# ============================================================
# Multi-dataset comparison main function
# ============================================================
def multi_dataset_frequency_comparison(
        dataset_dir,
        rs_dataset_names,
        nature_dataset_names,
        num_samples=500,
        save_csv_path="frequency_spectrum_comparison.csv",
        save_plot_path="frequency_spectrum_boxplot.png"
):
    os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
    os.makedirs(os.path.dirname(save_plot_path), exist_ok=True)

    all_stats = []
    all_data = []  # 用于绘制箱线图的原始数据

    # Analyze all remote-sensing datasets
    print("=" * 60)
    print("Analyzing remote-sensing datasets")
    print("=" * 60)
    for rs_dataset_name in rs_dataset_names:
        rs_dataset_path = os.path.join(dataset_dir, rs_dataset_name)
        if os.path.exists(rs_dataset_path):
            stats, ratios = analyze_dataset_frequency(rs_dataset_name, rs_dataset_path, 'RS', num_samples)
            all_stats.append(stats)
            # Format raw data for plotting
            for ratio in ratios:
                all_data.append({
                    'dataset_name': rs_dataset_name,
                    'dataset_type': 'RS',
                    'low_freq_ratio': ratio
                })

    # Analyze all natural-scene datasets
    print("\n" + "=" * 60)
    print("Analyzing natural-scene datasets")
    print("=" * 60)
    for nature_dataset_name in nature_dataset_names:
        nature_dataset_path = os.path.join(dataset_dir, nature_dataset_name)
        if os.path.exists(nature_dataset_path):
            stats, ratios = analyze_dataset_frequency(nature_dataset_name, nature_dataset_path, 'Natural', num_samples)
            all_stats.append(stats)
            # Format raw data for plotting
            for ratio in ratios:
                all_data.append({
                    'dataset_name': nature_dataset_name,
                    'dataset_type': 'Natural',
                    'low_freq_ratio': ratio
                })

    # Save statistics to CSV
    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(save_csv_path, index=False, float_format='%.4f')
    print(f"\n统计结果已保存至: {save_csv_path}")

    # Print overall comparison
    print("\n" + "=" * 60)
    print("Overall comparison")
    print("=" * 60)
    rs_mean = stats_df[stats_df['dataset_type'] == 'RS']['mean_low_freq_ratio'].mean()
    natural_mean = stats_df[stats_df['dataset_type'] == 'Natural']['mean_low_freq_ratio'].mean()
    print(f"遥感数据集平均低频占比: {rs_mean:.3f}")
    print(f"自然场景数据集平均低频占比: {natural_mean:.3f}")
    print(f"差异: {(rs_mean - natural_mean) * 100:.2f} 个百分点")

    # Generate boxplot
    plt.figure(figsize=(12, 8))
    sns.set_style("whitegrid")

    # Plot boxplot
    ax = sns.boxplot(
        x='dataset_name',
        y='low_freq_ratio',
        hue='dataset_type',
        data=pd.DataFrame(all_data),
        palette={'RS': DOMAIN_COLORS['RemoteSensingSat'], 'Natural': DOMAIN_COLORS['NaturalScene']},
        showmeans=True,
        meanprops={"marker": "o", "markerfacecolor": "white", "markeredgecolor": "black"}
    )

    # Set figure style
    ax.set_title('Frequency Spectrum Low-Frequency Energy Ratio Comparison', fontsize=16)
    ax.set_xlabel('Dataset', fontsize=14)
    ax.set_ylabel('Low-Frequency Energy Ratio', fontsize=14)
    ax.tick_params(axis='x', rotation=45)
    ax.legend(title='Dataset Type', fontsize=12)

    # Add grid
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_both(plt, save_plot_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"箱线图已保存至: {save_plot_path}")

    return stats_df


# ============================================================
# Entry function
# ============================================================
if __name__ == '__main__':
    # ======================
# Dataset path configuration
    # ======================
    DATASET_DIR = config.DATASET_DIR
    rs_dataset_names = config.CLS_IMAGE_NAMES
    nature_dataset_names = config.NATURAL_IMAGE_NAMES

    # Run comparison analysis
    stats_df = multi_dataset_frequency_comparison(
        dataset_dir=DATASET_DIR,
        rs_dataset_names=rs_dataset_names,
        nature_dataset_names=nature_dataset_names,
        num_samples=1000,  # 每个数据集采样1000张图像
        save_csv_path=os.path.join(config.RESULT_DIR, 'results', '04_Step1_Frequency_spectrum_analysis',
                                   'frequency_spectrum_comparison.csv'),
        save_plot_path=os.path.join(config.RESULT_DIR, 'results', '04_Step1_Frequency_spectrum_analysis',
                                    'frequency_spectrum_boxplot.png')
    )

    # Print full statistics table
    print("\n" + "=" * 60)
    print("Full statistics")
    print("=" * 60)
    print(stats_df.to_string(index=False))
