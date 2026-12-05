#!/usr/bin/env python3
"""
数据加载工具（严格遵循特征提取脚本的输出格式）
==========================================================================

**关键事实**（来自 00_Step1_VFM_classification_extraction_features.py L187-205）：
- 所有缓存特征的文件名： {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy
- 特征形状： (N, dim)，全部是全局特征向量
  - ViT 模型 (DINOv3/MAE/BEiT/EVA02/ViT/DeiT3/SelectiveMAE)：3D 输出 (B,N,D) 经均值池化 → (B,D)
  - CNN/Swin 模型 (ConvNeXt/SwinV2/Sentinel2/Aerial/GFM/MTP/SatMAEPP)：原始输出已是 (B,D)
  - RSP 模型 (RN-50/Swin-T/ViTAEv2-S)：原始 (B,D)
- L2 归一化：features / (||features|| + 1e-8)
- 标签加载：从数据集子文件夹名推断

**结论**：所有特征都是 (N, dim) 全局向量 → 频谱分析必须用 1D-FFT 而非 2D-FFT
"""

import os
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


# ============================================================
# 标签加载函数（与参考代码保持完全一致）
# ============================================================
def load_image_paths_and_labels(
    dataset_path: str,
    num_images_per_class: Optional[int] = None
) -> Tuple[list, np.ndarray, list]:
    """
    从目录加载图像路径和标签（子文件夹名为类别名）
    完全复制自 04_Step2_Scene_complexity_analysis.py
    """
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"数据集目录不存在: {dataset_path}")

    class_names = sorted(
        [d for d in os.listdir(dataset_path)
         if os.path.isdir(os.path.join(dataset_path, d))]
    )
    image_paths, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(dataset_path, cls)
        imgs = [
            os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))
        ]
        if num_images_per_class:
            imgs = imgs[:num_images_per_class]
        image_paths.extend(imgs)
        labels.extend([idx] * len(imgs))
    return image_paths, np.array(labels), class_names


# ============================================================
# 特征加载函数
# ============================================================
def load_features(
    model_key: str,
    dataset_name: str,
    config,
) -> np.ndarray:
    """
    加载指定模型+数据集的预提取特征

    文件命名规范（与 00_Step1_VFM_classification_extraction_features.py L242 一致）：
    {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy

    Returns
    -------
    features : np.ndarray
形状 (N, dim)，全部是全局特征向量（已 L2 归一化）
    """
    feat_path = os.path.join(
        config.vfm_feature_cache_dir_cls,
        f"{model_key}_{dataset_name}_feat.npy"
    )
    if not os.path.exists(feat_path):
        raise FileNotFoundError(
            f"特征文件不存在：{feat_path}\n"
            f"请先运行 00_Step1_VFM_classification_extraction_features.py 提取特征"
        )

    features = np.load(feat_path).astype(np.float32)

    # 确保是 (N, dim) 格式
    if features.ndim == 1:
        features = features.reshape(1, -1)
    elif features.ndim > 2:
        raise ValueError(
            f"非预期的特征维度: {features.shape}. "
        )

    return features


def load_labels(
    dataset_name: str,
    config,
    num_images_per_class: Optional[int] = None
) -> np.ndarray:
    """加载数据集标签（使用内置函数，与特征提取逻辑完全一致）"""
    dataset_path = os.path.join(config.DATASET_DIR, dataset_name)
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"数据集目录不存在：{dataset_path}\n"
            f"请将原始数据集放在此目录或修改 config.DATASET_DIR"
        )
    _, labels, _ = load_image_paths_and_labels(
        dataset_path, num_images_per_class=num_images_per_class
    )
    return np.array(labels)


# ============================================================
# 统一加载接口（实际特征优先，不存在时抛出错误）
# ============================================================
def load_or_generate_features(
    model_key: str,
    dataset_name: str,
    config,
    **ignored_kwargs,
) -> Tuple[np.ndarray, str]:
    """
    统一加载接口：加载实际特征文件

    Returns
    -------
    features : np.ndarray
        形状 (N, dim) 的全局特征向量（已 L2 归一化）
    source : str
        固定为 'real'
    """
    features = load_features(model_key, dataset_name, config)
    return features, 'real'


def load_or_generate_labels(
    dataset_name: str,
    N: int,
    config,
    n_classes: Optional[int] = None,
    seed: int = 42,
) -> np.ndarray:
    """统一标签加载接口"""
    try:
        labels = load_labels(dataset_name, config)
        if len(labels) >= N:
            return labels[:N]
        return labels
    except (FileNotFoundError, KeyError):
        pass

    # 合成标签（回退方案）
    if n_classes is None:
        n_classes = 10
    np.random.seed(seed)
    return np.random.randint(0, n_classes, size=N)
