#!/usr/bin/env python3
"""
Fréchet 重算 + MLRSNet 多标签 + 检索泄漏防护
=================================================================
P0-4B: 在不经逐数据集 z-score 的标准化的 L2 特征上重算 Fréchet 距离
P0-10: MLRSNet 多标签专用评估协议 (mAP, macro-F1, multi-label k-NN)
P1-4: 检索按 source image 分组划分，排除 self-match 和同图像实例

输入: {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy
输出: results/10_Combined_Fixes/
      - frechet_raw_l2.json, frechet_raw_l2.csv
      - mlrsnet_multilabel.json, mlrsnet_multilabel.csv
      - retrieval_group_split.json, retrieval_group_split.csv

说明: 三项联合分析脚本
创建日期: 2026-08-05
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy import linalg, stats
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_features, load_labels, load_image_paths_and_labels
from utils.saver import save_json, save_csv
from utils.config import Config


# ============================================================
# Part A: Fréchet Distance 重算 (P0-4B)
# ============================================================

def compute_frechet_l2(features_a: np.ndarray, features_b: np.ndarray) -> Dict:
    """
    计算原始 L2 归一化特征上的 Fréchet distance (不经逐维 z-score)。

    与原论文的区别:
    - 原论文: z-score(A) → z-score(B) → Fréchet(zA, zB)
- L2(A) → L2(B) → Fréchet(A_l2, B_l2)
- 保留原始均值和边际尺度差异，消除 z-score 人为均等化。

    Parameters
    ----------
    features_a, features_b: (N,d) numpy arrays, 已 L2 归一化

    Returns
    -------
    dict with: frechet_sq, mean_diff_sq, covariance_term, n_a, n_b
    """
    N_a, d = features_a.shape
    N_b = features_b.shape

    # 确保相同的 feature dimension
    assert d == features_b.shape[1], f"Dimension mismatch: {d} vs {features_b.shape[1]}"

    # 直接使用 L2 归一化特征（不再 z-score）
    mu_a = features_a.mean(axis=0)
    mu_b = features_b.mean(axis=0)
    sigma_a = np.cov(features_a.T)
    sigma_b = np.cov(features_b.T)

    # 均值差异项
    diff = mu_a - mu_b
    mean_diff_sq = np.dot(diff, diff)

    # 协方差结构项 (使用数值稳定版本)
    sqrt_sigma_a = linalg.sqrtm(sigma_a)
    if np.iscomplexobj(sqrt_sigma_a):
        sqrt_sigma_a = sqrt_sigma_a.real
    product = sqrt_sigma_a @ sigma_b @ sqrt_sigma_a
    sqrt_product = linalg.sqrtm(product)
    if np.iscomplexobj(sqrt_product):
        sqrt_product = sqrt_product.real
    covariance_term = np.trace(sigma_a + sigma_b - 2 * sqrt_product)

    frechet_sq = mean_diff_sq + max(covariance_term, 0)  # 确保非负

    return {
        "frechet_squared": float(frechet_sq),
        "frechet_distance": float(np.sqrt(max(frechet_sq, 0))),
        "mean_diff_squared": float(mean_diff_sq),
        "covariance_term": float(covariance_term),
        "n_a": N_a,
        "n_b": N_b,
    }


def compute_frechet_with_zscore(features_a: np.ndarray, features_b: np.ndarray) -> Dict:
    """
    与原论文一致的 Fréchet 计算（逐维 z-score 后）。

    用于对比：量化 z-score 预处理对 Fréchet estimand 的改变。
    """
    # z-score 标准化
    fa = (features_a - features_a.mean(axis=0)) / (features_a.std(axis=0) + 1e-8)
    fb = (features_b - features_b.mean(axis=0)) / (features_b.std(axis=0) + 1e-8)

    return compute_frechet_l2(fa, fb)  # z-score 后 L2 norm 近似 cos


def run_frechet_recomputation(config, models, datasets, natural_ref="ImageNet1K_val"):
    """
    对所有 model×dataset 对重算 Fréchet。

    两种版本:
1. L2-only：不经 z-score
    2. z-score (原版): 作为对比
    """
    results_l2 = {}
    results_zscore = {}

    for model_key in tqdm(models, desc="Fréchet recomputation"):
        model_data_l2 = {}
        model_data_zscore = {}

        # 加载自然场景参考（所有数据集的共同参考）
        try:
            ref_features = load_features(model_key, natural_ref, config)
        except FileNotFoundError:
            continue

        for ds_name in datasets:
            try:
                ds_features = load_features(model_key, ds_name, config)
                if ds_features is None or len(ds_features) < 10:
                    continue
            except FileNotFoundError:
                continue

# L2 only
            model_data_l2[ds_name] = compute_frechet_l2(ds_features, ref_features)
            # 原版: z-score
            model_data_zscore[ds_name] = compute_frechet_with_zscore(ds_features, ref_features)

        if model_data_l2:
            results_l2[model_key] = model_data_l2
            results_zscore[model_key] = model_data_zscore

    return results_l2, results_zscore


def compare_frechet_versions(results_l2, results_zscore):
    """比较 L2 版和 z-score 版 Fréchet 的差异"""
    comparison = []
    for model_key in results_l2:
        for ds_name in results_l2[model_key]:
            fl2 = results_l2[model_key][ds_name]["frechet_distance"]
            fzs = results_zscore[model_key][ds_name]["frechet_distance"]
            comparison.append({
                "model": model_key,
                "dataset": ds_name,
                "frechet_L2": fl2,
                "frechet_zscore": fzs,
                "ratio": fl2 / max(fzs, 1e-8),
                "abs_diff": fl2 - fzs,
            })
    return pd.DataFrame(comparison)


# ============================================================
# Part B: MLRSNet 多标签协议 (P0-10)
# ============================================================

def evaluate_multilabel_knn(features, labels_multilabel, k=5, test_size=0.3):
    """
    Multi-label k-NN 评估。

    - 对每个测试样本，找到 k 个最近邻
    - 聚合 k 个邻居的多标签分布
    - 计算 per-label average precision 和 macro-F1

    Parameters
    ----------
    features: (N, d) 特征矩阵
    labels_multilabel: (N, C) 多标签矩阵 (0/1)
    k: k-NN 的 k
    test_size: 测试集比例
    """
    N = len(features)
    n_test = int(N * test_size)
    indices = np.random.RandomState(42).permutation(N)
    train_idx = indices[n_test:]
    test_idx = indices[:n_test]

    # 计算余弦距离
    from sklearn.metrics.pairwise import cosine_similarity
    sim = cosine_similarity(features[test_idx], features[train_idx])

    # k-NN 预测
    preds = np.zeros((n_test, labels_multilabel.shape[1]))
    for i in range(n_test):
        top_k = np.argsort(sim[i])[-k:]
        preds[i] = labels_multilabel[train_idx[top_k]].mean(axis=0)

    y_true = labels_multilabel[test_idx]
    y_pred_binary = (preds >= 0.5).astype(int)

    # Per-label metrics
    aps = []
    f1s = []
    for c in range(labels_multilabel.shape[1]):
        if y_true[:, c].sum() == 0:
            continue  # 跳过无正例的类别
        aps.append(average_precision_score(y_true[:, c], preds[:, c]))
        f1s.append(f1_score(y_true[:, c], y_pred_binary[:, c], zero_division=0))

    # Macro averaging
    macro_AP = np.mean(aps) if aps else 0
    macro_F1 = np.mean(f1s) if f1s else 0

    # Exact match ratio (所有标签完全正确)
    exact_match = np.mean(np.all(y_true == y_pred_binary, axis=1))

    # Hamming loss
    hamming_loss = np.mean(y_true != y_pred_binary)

    return {
        "macro_AP": float(macro_AP),
        "macro_F1": float(macro_F1),
        "exact_match_ratio": float(exact_match),
        "hamming_loss": float(hamming_loss),
        "n_test": n_test,
        "n_active_labels": int(y_true.sum()),
        "n_labels": labels_multilabel.shape[1],
    }


def evaluate_multilabel_clustering(features, labels_multilabel, n_clusters=None):
    """
    适用于多标签数据的聚类评估。

    - 不计算 NMI/ARI（这些假设单标签）
    - 使用: per-cluster label distribution entropy、coverage、purity
    """
    from sklearn.cluster import KMeans

    n_clusters = n_clusters or labels_multilabel.shape[1]

    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    cluster_assignments = km.fit_predict(features)

    # Per-cluster statistics
    cluster_stats = []
    for c in range(n_clusters):
        mask = cluster_assignments == c
        if mask.sum() == 0:
            continue
        cluster_labels = labels_multilabel[mask]
        label_freq = cluster_labels.mean(axis=0)  # 每标签出现频率

        # 覆盖率: 该 cluster 涵盖了多少标签
        coverage = (label_freq > 0).sum() / labels_multilabel.shape[1]
        # 纯度-近似: 主要标签的平均频率
        purity = label_freq.max()

        cluster_stats.append({
            "cluster": c,
            "size": int(mask.sum()),
            "n_active_labels": int((label_freq > 0).sum()),
            "coverage": float(coverage),
            "purity": float(purity),
        })

    # 汇总指标
    avg_coverage = np.mean([s["coverage"] for s in cluster_stats])
    avg_purity = np.mean([s["purity"] for s in cluster_stats])

    return {
        "n_clusters": n_clusters,
        "avg_coverage": float(avg_coverage),
        "avg_purity": float(avg_purity),
        "cluster_details": cluster_stats,
        "note": "NMI/ARI not applicable for multi-label data; use coverage and purity instead",
    }


def run_mlrsnet_multilabel(config, models):
    """
    在 MLRSNetDataset 上运行多标签评估协议。

    前提: 需要 MLRSNet 的多标签 ground truth，标签存储格式为
    {config.DATASET_DIR}/MLRSNetDataset/ 按原始 dataset 结构，
    但多标签映射需要额外文件。

    替代方案: 如果多标签映射不可用，使用原单标签（多数标签）作为近似，
    但在文档中标注此限制。
    """
    results = {}
    ds_name = "MLRSNetDataset"
    ds_path = os.path.join(config.DATASET_DIR, ds_name)

    # 加载标签
    try:
        _, labels_single, class_names = load_image_paths_and_labels(ds_path)
        n_classes = len(class_names)
        print(f"  MLRSNet: {len(labels_single)} images, {n_classes} classes")
    except FileNotFoundError:
        print(f"  ⚠ MLRSNetDataset not found at {ds_path}")
        return results

    # 如果没有多标签映射文件，使用单标签近似并标注
    labels_multilabel_possible = False
    multilabel_path = os.path.join(ds_path, "multilabel_annotations.json")
    if os.path.exists(multilabel_path):
        with open(multilabel_path) as f:
            multilabel_data = json.load(f)
        labels_multilabel = np.array(multilabel_data["labels"])  # (N, C)
        labels_multilabel_possible = True
    else:
        # 退回到 one-hot 编码（单标签）
        labels_multilabel = np.zeros((len(labels_single), n_classes))
        labels_multilabel[np.arange(len(labels_single)), labels_single] = 1
        print(f"  ⚠ Multi-label annotations not found; using single-label as proxy")
        print(f"     This is a LIMITATION: MLRSNet is multi-label but evaluated as single-label")

    for model_key in tqdm(models, desc="MLRSNet multi-label"):
        try:
            features = load_features(model_key, ds_name, config)
        except FileNotFoundError:
            continue

        # 多标签 k-NN
        knn_result = evaluate_multilabel_knn(features, labels_multilabel, k=5)

        # 多标签聚类
        cluster_result = evaluate_multilabel_clustering(features, labels_multilabel)

        results[model_key] = {
            "multi_label_knn": knn_result,
            "multi_label_clustering": cluster_result,
            "has_true_multilabel": labels_multilabel_possible,
        }

    return results


# ============================================================
# Part C: 检索按源图像分组 (P1-4)
# ============================================================

def retrieval_with_group_split(features, labels, image_sources, k_values=[1, 5, 10]):
    """
    按源图像分组划分的检索评估。

    - query 和 gallery 来自不同的源图像 (source image)
    - 排除 self-match (query 自身)
    - 排除同图像实例 (相同 source image 的其他 crops)

    Parameters
    ----------
    features: (N, d)
    labels: (N,) class labels
    image_sources: (N,) source image identifiers (e.g., filenames)
    k_values: list of k for Recall@k
    """
    from sklearn.metrics.pairwise import cosine_similarity

    # 按源图像分组
    unique_sources = np.unique(image_sources)
    n_sources = len(unique_sources)

    # 如果源图像太少，退回到 standard split
    if n_sources < 10:
        print(f"  ⚠ Only {n_sources} source images; falling back to standard split")
        return None

    # 按类分层划分 source images
    source_labels = np.array([
        stats.mode(labels[image_sources == src], keepdims=True)[0][0]
        for src in unique_sources
    ])

    # 70/30 split by source
    rng = np.random.RandomState(42)
    test_sources = set()
    for cls in np.unique(source_labels):
        cls_sources = unique_sources[source_labels == cls]
        n_test_src = max(1, int(len(cls_sources) * 0.3))
        test_sources.update(rng.choice(cls_sources, n_test_src, replace=False))

    test_mask = np.isin(image_sources, list(test_sources))
    train_mask = ~test_mask

    features_query = features[test_mask]
    features_gallery = features[train_mask]
    labels_query = labels[test_mask]
    labels_gallery = labels[train_mask]
    sources_query = image_sources[test_mask]
    sources_gallery = image_sources[train_mask]

    # 计算 cosine similarity (query × gallery)
    sim = cosine_similarity(features_query, features_gallery)

    # 排除 self-match: 设置 query 与同源 gallery 的相似度为 -inf
    for i in range(len(features_query)):
        same_source_mask = sources_gallery == sources_query[i]
        sim[i, same_source_mask] = -np.inf

    # 计算 Recall@k 和 mAP
    n_query = len(features_query)
    recalls = {k: 0.0 for k in k_values}
    aps = []

    for i in range(n_query):
        # 排序
        ranked = np.argsort(sim[i])[::-1]
        relevant = labels_gallery[ranked] == labels_query[i]

        # Recall@k
        for k in k_values:
            if relevant[:k].any():
                recalls[k] += 1

        # Average Precision
        precisions = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
        aps.append(np.sum(precisions * relevant) / max(relevant.sum(), 1))

    for k in k_values:
        recalls[k] /= n_query

    mAP = np.mean(aps)

    # 同时计算 standard split (不按源图像) 用于对比
    # Standard: 随机抽样
    n_test_std = int(0.3 * len(features))
    indices = rng.permutation(len(features))
    train_std = indices[n_test_std:]
    test_std = indices[:n_test_std]

    sim_std = cosine_similarity(features[test_std], features[train_std])
    np.fill_diagonal(sim_std[:min(len(test_std), len(train_std))], -np.inf)  # exclude self

    recalls_std = {k: 0.0 for k in k_values}
    aps_std = []
    for i in range(len(test_std)):
        ranked = np.argsort(sim_std[i])[::-1]
        relevant = labels[train_std[ranked]] == labels[test_std[i]]
        for k in k_values:
            if relevant[:k].any():
                recalls_std[k] += 1
        precisions = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
        aps_std.append(np.sum(precisions * relevant) / max(relevant.sum(), 1))

    for k in k_values:
        recalls_std[k] /= len(test_std)
    mAP_std = np.mean(aps_std)

    return {
        "group_split": {
            "n_query": n_query,
            "n_gallery": len(features_gallery),
            "n_source_images": n_sources,
            **{f"Recall@{k}": float(recalls[k]) for k in k_values},
            "mAP": float(mAP),
        },
        "standard_split": {
            "n_query": len(test_std),
            "n_gallery": len(train_std),
            **{f"Recall@{k}": float(recalls_std[k]) for k in k_values},
            "mAP": float(mAP_std),
        },
        "leakage_check": {
            "n_self_matches_blocked": int(np.sum(
                np.isin(sources_query.reshape(-1, 1), sources_gallery.reshape(1, -1))
            )),
        },
    }


# ============================================================
# Part C: 检测数据集特征加载 (适配 00_Step1_VFM_detection_extraction_features.py)
# ============================================================
# 缓存路径结构:
#   {vfm_feature_cache_dir_det}/{dataset_name}/{model_key}/{split_type}/{class_name}_feat.npy
# 其中 split_type ∈ {"train_data", "val_data"}
# 原始图像路径:
#   {DATASET_DIR}/{dataset_name}/{split_type}/{class_name}/*.jpg

def load_det_features_by_class(
    model_key: str, dataset_name: str, split_type: str, config
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """
    加载检测数据集中某一个 split (train_data/val_data) 的所有类特征，
    合并为一个 (N, d) 数组，同时返回标签和源图像标识。

    缓存结构:
        det_cache/{dataset}/{model_key}/{split_type}/{class_name}_feat.npy

    返回:
        features: (N, d) 合并后的特征
        labels: (N,) 整数标签 (0..C-1)
        source_ids: (N,) 源图像标识 (从文件名提取)
    """
    det_cache = config.vfm_feature_cache_dir_det
    split_dir = os.path.join(det_cache, dataset_name, model_key, split_type)

    if not os.path.exists(split_dir):
        return None, None, None

    # 扫描所有类文件夹
    class_names = sorted([
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
    ])

    if not class_names:
        # 尝试直接读 .npy 文件 (非目录结构)
        npy_files = glob.glob(os.path.join(split_dir, "*.npy"))
        if npy_files:
            all_feats = []
            for fpath in sorted(npy_files):
                feat = np.load(fpath).astype(np.float32)
                if feat.ndim == 1:
                    feat = feat.reshape(1, -1)
                all_feats.append(feat)
            if all_feats:
                features = np.concatenate(all_feats, axis=0)
                labels = np.zeros(len(features), dtype=int)  # 无真实标签，占位
                source_ids = np.array([f"unknown_{i}" for i in range(len(features))])
                return features, labels, source_ids
        return None, None, None

    all_feats = []
    all_labels = []
    all_sources = []

    # 原始图像路径用于提取源图像标识
    img_root = os.path.join(config.DATASET_DIR, dataset_name, split_type)

    for cls_idx, cls_name in enumerate(class_names):
        # 加载特征
        feat_path = os.path.join(split_dir, cls_name, f"{cls_name}_feat.npy")
        if not os.path.exists(feat_path):
            # 尝试直接在 split_dir 下找
            feat_path = os.path.join(split_dir, f"{cls_name}_feat.npy")
        if not os.path.exists(feat_path):
            continue

        features = np.load(feat_path).astype(np.float32)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        n_samples = features.shape[0]

        all_feats.append(features)
        all_labels.extend([cls_idx] * n_samples)

        # 从原始图像文件名提取源图像标识
        cls_img_dir = os.path.join(img_root, cls_name)
        if os.path.exists(cls_img_dir):
            img_files = sorted([f for f in os.listdir(cls_img_dir)
                               if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))])
            # 提取源图像 ID: "P0001_car_1.jpg" → "P0001"
            for fname in img_files[:n_samples]:
                # 去掉类别后缀和序号: P0001_car_1 → P0001
                base = os.path.splitext(fname)[0]
                # 尝试多种命名模式
                parts = base.rsplit('_', 2)  # P0001, car, 1 → 取 P0001
                if len(parts) >= 3:
                    source_id = parts[0]
                elif len(parts) == 2:
                    source_id = parts[0]
                else:
                    source_id = base
                all_sources.append(source_id)
        else:
            # 回退: 使用类名+索引
            all_sources.extend([f"{cls_name}_{i}" for i in range(n_samples)])

    if not all_feats:
        return None, None, None

    return (
        np.concatenate(all_feats, axis=0),
        np.array(all_labels, dtype=int),
        np.array(all_sources),
    )


def run_retrieval_audit(config, models, datasets):
    """
    对所有 model×dataset 对运行按源图像分组的检索评估。

    使用检测数据集已有的 train/val split:
    - gallery: train_data (已知图像)
    - query: val_data (未见图像)
    - 确保 query 和 gallery 没有共享源图像

    同时计算 standard split (随机划分，不按源图像) 用于对比泄漏程度。
    """
    import re

    results = {}

    for model_key in tqdm(models, desc="Retrieval split audit"):
        model_results = {}

        for ds_name in datasets:
            # Load train (gallery) and val (query) features
            train_feat, train_labels, train_sources = load_det_features_by_class(
                model_key, ds_name, "train_data", config
            )
            val_feat, val_labels, val_sources = load_det_features_by_class(
                model_key, ds_name, "val_data", config
            )

            if train_feat is None or val_feat is None:
                print(f"  ⚠ {model_key}/{ds_name}: features not found, skip")
                continue
            if len(train_feat) < 10 or len(val_feat) < 10:
                print(f"  ⚠ {model_key}/{ds_name}: too few samples, skip")
                continue

            # ── Protocol A: Group split (query/gallery from different source images) ──
            # 在现有 train/val split 基础上，确保 query 中没有与 gallery 共享源图像
            train_source_set = set(train_sources)
            val_source_set = set(val_sources)
            shared_sources = val_source_set & train_source_set

            # 调试输出：显示源 ID 分布
            n_total_val = len(val_feat)
            n_shared_val = int(np.sum(np.isin(val_sources, list(shared_sources))))
            print(f"  {ds_name}: val={n_total_val}, train_sources={len(train_source_set)}, "
                  f"val_sources={len(val_source_set)}, shared={len(shared_sources)}, "
                  f"shared_in_val={n_shared_val}/{n_total_val}")

            if shared_sources:
                keep_mask = np.array([s not in shared_sources for s in val_sources])
                val_feat_filtered = val_feat[keep_mask]
                val_labels_filtered = val_labels[keep_mask]
                val_sources_filtered = val_sources[keep_mask]
                n_removed = (~keep_mask).sum()
            else:
                val_feat_filtered = val_feat
                val_labels_filtered = val_labels
                val_sources_filtered = val_sources
                n_removed = 0

            # 边界情况：如果过滤后 query 为空 (train/val 全部共享源图像)
            # 退回到 random split within all data，按 source 分组重划分
            if len(val_feat_filtered) < 5:
                print(f"    ⚠ Group-split removed {n_removed}/{n_total_val} samples; "
                      f"falling back to source-stratified random split")
                all_feat_all = np.concatenate([train_feat, val_feat], axis=0)
                all_labels_all = np.concatenate([train_labels, val_labels], axis=0)
                all_sources_all = np.concatenate([train_sources, val_sources], axis=0)

                # 按 source 分组，再随机划分
                unique_sources_all = np.unique(all_sources_all)
                rng = np.random.RandomState(42)
                rng.shuffle(unique_sources_all)
                n_src_gallery = max(1, int(len(unique_sources_all) * 0.7))
                gallery_src = set(unique_sources_all[:n_src_gallery])
                query_src = set(unique_sources_all[n_src_gallery:])

                g_mask = np.array([s in gallery_src for s in all_sources_all])
                q_mask = np.array([s in query_src for s in all_sources_all])

                val_feat_filtered = all_feat_all[q_mask]
                val_labels_filtered = all_labels_all[q_mask]
                train_feat_for_group = all_feat_all[g_mask]
                train_labels_for_group = all_labels_all[g_mask]
                n_total_val = len(val_feat_filtered)
                n_total_train = len(train_feat_for_group)
                n_removed = 0  # 不再标记为"移除"（整份重新划分了）
            else:
                train_feat_for_group = train_feat
                train_labels_for_group = train_labels
                n_total_train = len(train_feat)

            # 计算 cosine similarity
            from sklearn.metrics.pairwise import cosine_similarity
            sim = cosine_similarity(val_feat_filtered, train_feat_for_group)

            k_values = [1, 5, 10]
            recalls = {k: 0.0 for k in k_values}
            aps = []
            n_query = len(val_feat_filtered)

            for i in range(n_query):
                ranked = np.argsort(sim[i])[::-1]
                relevant = train_labels_for_group[ranked] == val_labels_filtered[i]

                for k in k_values:
                    if relevant[:k].any():
                        recalls[k] += 1

                precisions = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
                aps.append(np.sum(precisions * relevant) / max(relevant.sum(), 1))

            for k in k_values:
                recalls[k] /= n_query
            mAP = float(np.mean(aps))

            # ── Protocol B: Standard split (对比，可能有泄漏) ──
            # 合并 train+val，随机划分
            all_feat = np.concatenate([train_feat, val_feat], axis=0)
            all_labels = np.concatenate([train_labels, val_labels], axis=0)
            all_sources = np.concatenate([train_sources, val_sources], axis=0)

            rng = np.random.RandomState(42)
            n_gallery = len(train_feat)
            indices = rng.permutation(len(all_feat))
            gallery_idx = indices[:n_gallery]
            query_idx = indices[n_gallery:]

            sim_std = cosine_similarity(all_feat[query_idx], all_feat[gallery_idx])
            # 排除 self-match
            for i in range(min(len(query_idx), len(gallery_idx))):
                sim_std[i, i] = -np.inf

            recalls_std = {k: 0.0 for k in k_values}
            aps_std = []

            for i in range(len(query_idx)):
                ranked = np.argsort(sim_std[i])[::-1]
                relevant = all_labels[gallery_idx[ranked]] == all_labels[query_idx[i]]

                for k in k_values:
                    if relevant[:k].any():
                        recalls_std[k] += 1

                precisions = np.cumsum(relevant) / (np.arange(len(relevant)) + 1)
                aps_std.append(np.sum(precisions * relevant) / max(relevant.sum(), 1))

            for k in k_values:
                recalls_std[k] /= len(query_idx)
            mAP_std = float(np.mean(aps_std))

            model_results[ds_name] = {
                "group_split": {
                    "n_query": n_query,
                    "n_gallery": n_total_train,
                    "method": "source-stratified split" if len(val_feat_filtered) < 5 else "original train/val with source dedup",
                    "n_shared_sources_removed": int(n_removed),
                    **{f"Recall@{k}": float(recalls[k]) for k in k_values},
                    "mAP": mAP,
                },
                "standard_split": {
                    "n_query": len(query_idx),
                    "n_gallery": len(gallery_idx),
                    **{f"Recall@{k}": float(recalls_std[k]) for k in k_values},
                    "mAP": mAP_std,
                },
                "leakage_assessment": {
                    "n_shared_sources": len(shared_sources),
                    "source_leakage_rate": float(len(shared_sources) / max(len(set(val_sources)), 1)),
                    "note": (
                        "If mAP_group < mAP_standard, source leakage inflated standard results. "
                        "Difference = leakage effect magnitude."
                    ),
                },
            }

        if model_results:
            results[model_key] = model_results

    return results


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Combined Fixes: Fréchet + MLRSNet + Retrieval")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--run_frechet", action="store_true",
                        help="run Part A (Frechet recount); off by default")
    parser.add_argument("--run_mlrsnet", action="store_true",
                        help="run Part B (MLRSNet multi-label); off by default")
    parser.add_argument("--run_retrieval", action="store_true", help="run Part C (retrieval split audit); OOMs on the tall validation sets")
    args = parser.parse_args()

    config = Config()
    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Combined_Fixes"
    )
    os.makedirs(output_dir, exist_ok=True)

    # 模型列表 (使用有特征缓存的模型)
    models = list(config.VFM_MODELS.keys())
    datasets = config.CLS_IMAGE_NAMES
    det_datasets = config.DET_CROP_IMAGE_NAMES

    # ============================================================
    # Fix A: Fréchet recomputation
    # ============================================================
    if args.run_frechet:
        print(f"\n{'='*60}")
        print("Part A: Fréchet Distance Recomputation (P0-4B)")
        print(f"{'='*60}")

        results_l2, results_zscore = run_frechet_recomputation(config, models, datasets)
        comparison_df = compare_frechet_versions(results_l2, results_zscore)

        print(f"\n  Fréchet comparison (L2 vs z-score):")
        print(f"  Mean ratio (L2 / z-score): {comparison_df['ratio'].median():.3f}")
        print(f"  Mean abs diff: {comparison_df['abs_diff'].median():.3f}")
        print(f"  % where L2 > z-score: {(comparison_df['ratio'] > 1.0).mean()*100:.1f}%")

        save_json(results_l2, os.path.join(output_dir, "frechet_l2_all_models.json"))
        save_csv(comparison_df, os.path.join(output_dir, "frechet_l2_vs_zscore_comparison.csv"))

    # ============================================================
    # Fix B: MLRSNet multi-label
    # ============================================================
    if args.run_mlrsnet:
        print(f"\n{'='*60}")
        print("Part B: MLRSNet Multi-Label Protocol (P0-10)")
        print(f"{'='*60}")

        mlrsnet_results = run_mlrsnet_multilabel(config, models)
        if mlrsnet_results:
            # 汇总
            summary_rows = []
            for model_key, result in mlrsnet_results.items():
                summary_rows.append({
                    "model": model_key,
                    "macro_AP_knn": result["multi_label_knn"]["macro_AP"],
                    "macro_F1_knn": result["multi_label_knn"]["macro_F1"],
                    "exact_match": result["multi_label_knn"]["exact_match_ratio"],
                    "hamming_loss": result["multi_label_knn"]["hamming_loss"],
                    "cluster_coverage": result["multi_label_clustering"]["avg_coverage"],
                    "cluster_purity": result["multi_label_clustering"]["avg_purity"],
                    "has_true_multilabel": result["has_true_multilabel"],
                })
            summary_df = pd.DataFrame(summary_rows)
            print(f"\n  MLRSNet multi-label summary:")
            print(summary_df.head(8).to_string(index=False))

            save_json(mlrsnet_results, os.path.join(output_dir, "mlrsnet_multilabel_results.json"))
            save_csv(summary_df, os.path.join(output_dir, "mlrsnet_multilabel_summary.csv"))

    # ============================================================
    # Fix C: Retrieval group split
    # ============================================================
    if args.run_retrieval:
        print(f"\n{'='*60}")
        print("Part C: Retrieval Group-Split Audit (P1-4)")
        print(f"{'='*60}")

        retrieval_results = run_retrieval_audit(config, models[:8], det_datasets[:3])
        # 仅前8个模型 × 3个检测数据集（避免过长运行时间）

        # 比较 group split vs standard split
        leak_comparison = []
        for model_key, model_data in retrieval_results.items():
            for ds_name, result in model_data.items():
                gs = result["group_split"]
                ss = result["standard_split"]
                leak_comparison.append({
                    "model": model_key,
                    "dataset": ds_name,
                    "mAP_group": gs["mAP"],
                    "mAP_standard": ss["mAP"],
                    "delta_mAP": gs["mAP"] - ss["mAP"],
                    "Recall1_group": gs["Recall@1"],
                    "Recall1_standard": ss["Recall@1"],
                })

        leak_df = pd.DataFrame(leak_comparison)
        print(f"\n  Retrieval leakage check:")
        print(f"  Mean mAP (group split): {leak_df['mAP_group'].mean():.4f}")
        print(f"  Mean mAP (standard):    {leak_df['mAP_standard'].mean():.4f}")
        print(f"  Mean delta:             {leak_df['delta_mAP'].mean():.4f}")
        print(f"  % with mAP drop:        {(leak_df['delta_mAP'] < 0).mean()*100:.1f}%")

        save_json(retrieval_results, os.path.join(output_dir, "retrieval_group_split_results.json"))
        save_csv(leak_df, os.path.join(output_dir, "retrieval_leakage_comparison.csv"))

    print(f"\n{'='*60}")
    print(f"✅ All combined fixes completed. Results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
