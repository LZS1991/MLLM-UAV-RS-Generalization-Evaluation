"""
图像属性提取模块：光照水平 + 纹理复杂度
=========================================
理论基础：
  - Retinex 理论 (Land & McCann, 1971): 光照-反射分解
  - GLCM 纹理分析 (Haralick et al., 1973): 灰度共生矩阵

依赖：numpy, scipy, Pillow, tqdm
所有的图像读取与基础处理均通过 PIL 完成，不依赖 OpenCV。
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
from scipy.ndimage import gaussian_filter, generic_filter
from tqdm import tqdm

Image.MAX_IMAGE_PIXELS = 2300000000

# ============================================================
# 一、光照水平估计
# ============================================================

@dataclass
class IlluminationResult:
    """光照估计完整结果"""
    illumination: float  # 主指标：加权亮度均值 [0, 255]
    channel_means: Tuple[float, float, float]  # (R, G, B) 各通道均值
    channel_stds: Tuple[float, float, float]  # (R, G, B) 各通道标准差
    luminance_std: float  # 亮度标准差
    retinex_illumination: Optional[float] = None  # Retinex 光照分量均值


def _to_grayscale_luminance(img_rgb: np.ndarray) -> np.ndarray:
    """
    使用人眼感知加权将 RGB 图像转为灰度（BT.601 标准）。
    权重：R 0.299, G 0.587, B 0.114
    """
    return 0.299 * img_rgb[:, :, 0] + 0.587 * img_rgb[:, :, 1] + 0.114 * img_rgb[:, :, 2]


def compute_illumination(image_path: str,
                         method: str = 'weighted_luminance',
                         enable_retinex: bool = False,
                         scale: float = 1.0) -> float:
    """
    计算单张图像的光照水平。

    参数:
        image_path  : 图像文件路径
        method      : 'weighted_luminance' (默认), 'mean_rgb', 'gray_mean'
        enable_retinex: 是否启用 Retinex 高级光照估计（仅对详细版有影响，本函数忽略）
        scale       : 缩放比例 (<1 时先缩放图像以加速)

    返回:
        float: 光照水平 [0, 255]，值越小越暗
    """
    img = Image.open(image_path).convert('RGB')
    if 1.0 > scale > 0:
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    arr = np.array(img, dtype=np.float64)  # (H, W, 3) RGB

    if method in ('weighted_luminance', 'gray_mean'):
        # 加权亮度
        gray = _to_grayscale_luminance(arr)
        return float(np.mean(gray))
    elif method == 'mean_rgb':
        return float(np.mean(arr))
    else:
        raise ValueError(f"未知方法: {method}")


def compute_illumination_detailed(image_path: str,
                                  scale: float = 1.0) -> IlluminationResult:
    """
    详细光照估计，返回 IlluminationResult 完整信息。
    包含：加权亮度、三通道均值/标准差、亮度标准差以及 Retinex 光照分量。
    """
    img = Image.open(image_path).convert('RGB')
    if 1.0 > scale > 0:
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    arr = np.array(img, dtype=np.float64)  # (H, W, 3) RGB
    gray = _to_grayscale_luminance(arr)

    # 逐通道统计
    r_mean, g_mean, b_mean = arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()
    r_std, g_std, b_std = arr[:, :, 0].std(), arr[:, :, 1].std(), arr[:, :, 2].std()

    luminance_std = float(gray.std())

    # Retinex 光照估计 (基于 LIME 简化版)
    initial_illum = arr.max(axis=2)  # 逐像素取 R,G,B 最大值
    kernel_size = max(15, min(img.height, img.width) // 20)
    # scipy 高斯滤波，sigma 设置较大以实现平滑
    illum_map = gaussian_filter(initial_illum, sigma=kernel_size / 3, truncate=2.0)

    return IlluminationResult(
        illumination=float(np.mean(gray)),
        channel_means=(r_mean, g_mean, b_mean),
        channel_stds=(r_std, g_std, b_std),
        luminance_std=luminance_std,
        retinex_illumination=float(illum_map.mean())
    )


# ============================================================
# 二、纹理复杂度计算（基于 GLCM + 局部方差）
# ============================================================

@dataclass
class TextureResult:
    """纹理复杂度完整结果"""
    texture_complexity: float  # 主指标：GLCM 综合评分 [0, 1]
    contrast: float  # GLCM 对比度
    energy: float  # GLCM 能量
    entropy: float  # GLCM 熵
    homogeneity: float  # GLCM 同质性
    lvs: float  # 局部方差统计纹理强度


def _build_glcm(image: np.ndarray,
                distance: int = 1,
                angle: float = 0.0,
                levels: int = 16) -> np.ndarray:
    """
    从量化灰度图像构建 GLCM（零 skimage 依赖）。

    参数:
        image   : 量化后的灰度图 (dtype=int, 值域 [0, levels-1])
        distance: 像素对距离
        angle   : 方向角 (弧度)
        levels  : 灰度级数

    返回:
        glcm: (levels, levels) 归一化共生矩阵
    """
    h, w = image.shape
    glcm = np.zeros((levels, levels), dtype=np.float64)

    dx = int(round(distance * np.cos(angle)))
    dy = int(round(distance * np.sin(angle)))

    if dx >= 0:
        x_start, x_end = 0, w - dx
    else:
        x_start, x_end = -dx, w
    if dy >= 0:
        y_start, y_end = 0, h - dy
    else:
        y_start, y_end = -dy, h

    for y in range(y_start, y_end):
        for x in range(x_start, x_end):
            i = int(image[y, x])
            j = int(image[y + dy, x + dx])
            glcm[i, j] += 1

    # 对称化
    glcm = glcm + glcm.T
    total = glcm.sum()
    if total > 0:
        glcm /= total
    return glcm


def _compute_glcm_features(glcm: np.ndarray) -> Dict[str, float]:
    """
    从归一化 GLCM 计算 Haralick 特征 (Contrast, Energy, Entropy, Homogeneity)。
    """
    levels = glcm.shape[0]
    i_grid, j_grid = np.mgrid[0:levels, 0:levels]

    contrast = np.sum((i_grid - j_grid) ** 2 * glcm)
    energy = np.sum(glcm ** 2)
    eps = 1e-8
    entropy = -np.sum(glcm * np.log(glcm + eps))
    homogeneity = np.sum(glcm / (1 + np.abs(i_grid - j_grid)))

    return {
        'contrast': contrast,
        'energy': energy,
        'entropy': entropy,
        'homogeneity': homogeneity,
    }


def _avg_glcm_features(gray_img: np.ndarray,
                       distances: List[int] = None,
                       angles: List[float] = None,
                       levels: int = 16) -> Dict[str, float]:
    """
    计算灰度图像的 GLCM 特征（多方向/多距离平均）。
    """
    if distances is None:
        distances = [1, 2]
    if angles is None:
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

    # 灰度量化
    gray_min, gray_max = gray_img.min(), gray_img.max()
    if gray_max > gray_min:
        quantized = ((gray_img - gray_min) / (gray_max - gray_min) * (levels - 1)).astype(np.int32)
    else:
        quantized = np.zeros_like(gray_img, dtype=np.int32)
    quantized = np.clip(quantized, 0, levels - 1)

    all_features = []
    for d in distances:
        for ang in angles:
            glcm = _build_glcm(quantized, distance=d, angle=ang, levels=levels)
            all_features.append(_compute_glcm_features(glcm))

    avg = {}
    for key in all_features[0].keys():
        avg[key] = np.mean([f[key] for f in all_features])
    return avg


def compute_texture(image_path: str,
                    scale: float = 1.0,
                    levels: int = 16,
                    distances: List[int] = None,
                    angles: List[float] = None) -> float:
    """
    计算单张图像的纹理复杂度 (GLCM 综合评分)。

    参数:
        image_path : 图像路径
        scale      : 缩放比例 (加速大图处理)
        levels     : 灰度量化级数 (推荐 16，依据侯群群等，2013)
        distances  : GLCM 距离列表
        angles     : GLCM 方向列表 (弧度)

    返回:
        float: 纹理复杂度 [0, 1]，越大纹理越复杂
    """
    img = Image.open(image_path).convert('L')  # 直接转为灰度
    if 1.0 > scale > 0:
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    gray = np.array(img, dtype=np.float64)
    feats = _avg_glcm_features(gray, distances, angles, levels)

    # 归一化
    contrast_norm = np.clip(feats['contrast'] / ((levels - 1) ** 2), 0, 1)
    entropy_max = np.log(levels ** 2)
    entropy_norm = np.clip(feats['entropy'] / entropy_max, 0, 1) if entropy_max > 0 else 0.0
    homogeneity_norm = np.clip(feats['homogeneity'], 0, 1)
    energy_norm = np.clip(feats['energy'], 0, 1)

    # 综合评分（加权融合）
    complexity = (
            0.35 * contrast_norm +
            0.30 * entropy_norm +
            0.15 * (1.0 - homogeneity_norm) +
            0.20 * (1.0 - energy_norm)
    )
    return float(np.clip(complexity, 0.0, 1.0))


def compute_texture_detailed(image_path: str,
                             scale: float = 1.0,
                             levels: int = 16,
                             local_window_size: int = 7) -> TextureResult:
    """
    详细纹理计算，返回 TextureResult（含 GLCM 各分量和 LVS）。
    """
    img = Image.open(image_path).convert('L')
    if 1.0 > scale > 0:
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    gray = np.array(img, dtype=np.float64)
    feats = _avg_glcm_features(gray, levels=levels)

    contrast_norm = np.clip(feats['contrast'] / ((levels - 1) ** 2), 0, 1)
    entropy_max = np.log(levels ** 2)
    entropy_norm = np.clip(feats['entropy'] / entropy_max, 0, 1) if entropy_max > 0 else 0.0
    homogeneity_norm = np.clip(feats['homogeneity'], 0, 1)
    energy_norm = np.clip(feats['energy'], 0, 1)

    complexity = np.clip(
        0.35 * contrast_norm + 0.30 * entropy_norm +
        0.15 * (1.0 - homogeneity_norm) + 0.20 * (1.0 - energy_norm),
        0.0, 1.0
    )

    # 局部方差统计 (LVS)
    win = local_window_size if local_window_size % 2 == 1 else local_window_size + 1
    local_std = generic_filter(gray, np.std, size=win, mode='reflect')
    lvs_raw = float(np.mean(local_std))
    lvs = np.clip(lvs_raw / 128.0, 0.0, 1.0)

    return TextureResult(
        texture_complexity=complexity,
        contrast=feats['contrast'],
        energy=feats['energy'],
        entropy=feats['entropy'],
        homogeneity=feats['homogeneity'],
        lvs=lvs
    )


# ============================================================
# 三、批量处理辅助函数（含进度条）
# ============================================================

def build_image_attributes(image_paths: List[str],
                           annotation_dir: Optional[str] = None,
                           n_workers: int = 1) -> 'pd.DataFrame':
    """
    批量提取图像属性（光照 + 纹理），返回 DataFrame。
    需要 pandas 和 tqdm 已在运行环境中安装。
    """
    import pandas as pd

    def process(p):
        try:
            illum = compute_illumination(p)
            tex = compute_texture(p)
            return {'illumination': illum, 'texture_complexity': tex}
        except Exception as e:
            print(f"处理失败 {p}: {e}")
            return {'illumination': np.nan, 'texture_complexity': np.nan}

    if n_workers > 1:
        results = []
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            future_to_path = {executor.submit(process, p): p for p in image_paths}
            with tqdm(total=len(image_paths), desc="提取图像属性") as pbar:
                for future in as_completed(future_to_path):
                    results.append(future.result())
                    pbar.update(1)
        # 保持结果顺序与原路径列表一致（as_completed 顺序不定）
        # 如果强需顺序，需额外处理；但此处仅收集所有结果，顺序无关紧要
    else:
        results = [process(p) for p in tqdm(image_paths, desc="提取图像属性")]

    return pd.DataFrame(results)


# 模型权重路径（根据操作系统自动切换）
CUSTOM_CACHE_DIR = "/home/lzs2851/MLLMModels/huggingface/"
TORCH_WEIGHTS_PATH = "/home/lzs2851/MLLMModels/hub/checkpoints/"
DATASET_DIR = "/home/lzs2851/20251102_MLLMGeneralizationEvaluation/"
if os.name == 'nt':
    DATASET_DIR = "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/"
    CUSTOM_CACHE_DIR = "G:/98_MLLMModels/huggingface/"
    TORCH_WEIGHTS_PATH = "G:/98_MLLMModels/hub/checkpoints/"

dataset_names = ["UCMerced_LandUse", "AID", "HelloRS32", "Million_AID", "MLRSNetDataset"]
for dataset_name in dataset_names:
    dataset_root = os.path.join(DATASET_DIR, dataset_name)
    # 遍历文件夹及子文件夹下左右图片，并将其绝对路径保存到列表中
    image_paths = []
    for root, dirs, files in os.walk(dataset_root):
        for file in files:
            if file.endswith(".jpg") or file.endswith(".png") or file.endswith(".tif"):
                image_paths.append(os.path.join(root, file))

    # 批量提取
    df_attr = build_image_attributes(image_paths)
    # 或者保存为一个带文件名的总表（推荐，便于对齐图像）
    df_attr.insert(0, 'image_path', image_paths)

    result_dir = "./results/P1_Step1_A_Image_attribute"
    os.makedirs(result_dir, exist_ok=True)
    df_attr.to_csv(result_dir + '/image_attributes_{}.csv'.format(dataset_name), index=False)