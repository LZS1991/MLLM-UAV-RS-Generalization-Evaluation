#!/usr/bin/env python3
"""
基于特征提取结果计算 Fisher 判别比、类间/类内距离比，并生成汇总表格
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from tqdm import tqdm
from utils.config import Config

# 配置加载
config = Config()
# 全局参数
DATASET_NAMES = config.DET_CROP_IMAGE_NAMES
SPLIT_TYPES = ["train_data", "val_data"]
MODELS = config.VFM_MODELS
FEATURE_CACHE_ROOT = config.vfm_feature_cache_dir_det


# 距离计算函数
# def calculate_intra_class_distance(features):
#     """计算类内距离（平均样本间欧氏距离）"""
#     if len(features) <= 1:
#         return 0.0
#     # 计算所有样本对的欧氏距离
#     dist_matrix = cdist(features, features, metric='euclidean')
#     # 排除对角线（自身距离），计算平均值
#     intra_dist = np.mean(dist_matrix[np.triu_indices_from(dist_matrix, k=1)])
#     return intra_dist

def calculate_intra_class_distance(features, max_samples=10000, random_state=42):
    """
    计算类内平均欧氏距离（通过随机采样样本对避免内存爆炸）

    Parameters:
        features: np.ndarray, shape (n_samples, n_features)
        max_samples: int, 最多使用的样本对数量（当 n 很大时自动采样）
        random_state: int, 随机种子
    """
    n = len(features)
    if n <= 1:
        return 0.0

    # 如果样本量小于阈值，仍用全部成对距离（此时矩阵不会太大）
    if n <= 3000:  # 3000x3000 矩阵约 72 MB，很安全
        dist_matrix = cdist(features, features, metric='euclidean')
        return float(np.mean(dist_matrix[np.triu_indices_from(dist_matrix, k=1)]))

    # 样本量很大时，随机采样固定数量的样本对
    rng = np.random.RandomState(random_state)
    # 生成 max_samples 个不重复的样本对 (i, j)，i < j
    # 直接生成随机索引，允许极低概率重复，但影响可忽略
    idx_i = rng.randint(0, n, size=max_samples)
    idx_j = rng.randint(0, n, size=max_samples)
    # 确保 i != j
    mask = idx_i == idx_j
    # 对相等的那些对，重新随机采样 j
    idx_j[mask] = (idx_j[mask] + rng.randint(1, n, size=mask.sum())) % n
    # 注意：仍然可能有 i==j 的极小概率，可再检查一次但影响极小，忽略

    # 取出对应的特征向量并计算距离
    diff = features[idx_i] - features[idx_j]
    dists = np.linalg.norm(diff, axis=1)
    return float(np.mean(dists))


# def calculate_inter_class_distance(class_centers):
#     """计算类间距离（类别中心间平均欧氏距离）"""
#     if len(class_centers) <= 1:
#         return 0.0
#     dist_matrix = cdist(class_centers, class_centers, metric='euclidean')
#     inter_dist = np.mean(dist_matrix[np.triu_indices_from(dist_matrix, k=1)])
#     return inter_dist

def calculate_inter_class_distance(class_centers, max_samples=5000, random_state=42):
    """计算类间平均欧氏距离（当类别很多时用采样）"""
    n = len(class_centers)
    if n <= 1:
        return 0.0
    if n <= 3000:
        dist_matrix = cdist(class_centers, class_centers, metric='euclidean')
        return float(np.mean(dist_matrix[np.triu_indices_from(dist_matrix, k=1)]))

    rng = np.random.RandomState(random_state)
    idx_i = rng.randint(0, n, size=max_samples)
    idx_j = rng.randint(0, n, size=max_samples)
    mask = idx_i == idx_j
    idx_j[mask] = (idx_j[mask] + rng.randint(1, n, size=mask.sum())) % n
    diff = class_centers[idx_i] - class_centers[idx_j]
    dists = np.linalg.norm(diff, axis=1)
    return float(np.mean(dists))


def compute_fisher_metrics(feat_dir, dataset_name, split_type, model_key):
    """
    计算单个模型-数据集-划分的 Fisher 判别比
    返回: dict (intra_dist: 类内平均距离, inter_dist: 类间平均距离, fisher_ratio: 类间/类内)
    """
    # 1. 加载所有类别的特征
    class_feats = {}
    class_centers = []
    intra_dist_list = []

    cls_dir = os.path.join(feat_dir, dataset_name, model_key, split_type)
    if not os.path.exists(cls_dir):
        return {"intra_dist": np.nan, "inter_dist": np.nan, "fisher_ratio": np.nan}

    for cls_feature_file in os.listdir(cls_dir):
        cls_name = cls_feature_file.split(".")[0]
        feat_path = os.path.join(cls_dir, cls_feature_file)
        if not os.path.exists(feat_path):
            continue
        # 加载特征
        feats = np.load(feat_path)
        # 对特征进行归一化
        feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        if len(feats) == 0:
            continue
        class_feats[cls_name] = feats

        # 计算类内距离
        intra_dist = calculate_intra_class_distance(feats)
        intra_dist_list.append(intra_dist)

        # 计算类别中心
        cls_center = np.mean(feats, axis=0)
        class_centers.append(cls_center)

    # 无有效类别时返回NaN
    if len(class_feats) < 2:
        return {"intra_dist": np.nan, "inter_dist": np.nan, "fisher_ratio": np.nan}

    # 2. 计算平均类内距离和类间距离
    avg_intra_dist = np.mean(intra_dist_list)
    inter_dist = calculate_inter_class_distance(np.array(class_centers))

    # 3. 计算Fisher判别比（避免除零）
    fisher_ratio = inter_dist / (avg_intra_dist + 1e-8)

    return {
        "intra_dist": round(avg_intra_dist, 4),
        "inter_dist": round(inter_dist, 4),
        "fisher_ratio": round(fisher_ratio, 4)
    }


def generate_metrics_table():
    """生成所有模型-数据集的Fisher判别比汇总表格"""
    # 初始化结果列表
    results = []

    # 遍历所有模型、数据集、划分
    for model_key in tqdm(MODELS.keys(), desc="计算模型指标"):
        for dataset_name in DATASET_NAMES:
            for split_type in SPLIT_TYPES:
                # 计算指标
                metrics = compute_fisher_metrics(
                    FEATURE_CACHE_ROOT, dataset_name, split_type, model_key
                )

                # 整理结果
                results.append({
                    "模型名称": model_key,
                    "数据集": dataset_name,
                    "数据划分": split_type,
                    "类内平均距离(a)": metrics["intra_dist"],
                    "类间平均距离(b)": metrics["inter_dist"],
                    "Fisher判别比(b/a)": metrics["fisher_ratio"]
                })

    # 转换为DataFrame
    df = pd.DataFrame(results)

# 保存为 CSV
    # 1. 保存总表
    total_csv_path = os.path.join(config.RESULT_DIR,
                                  "results/07_Step3_01_object_feature_separability_calculation/fisher_metrics_summary_all.csv")
    os.makedirs(os.path.dirname(total_csv_path), exist_ok=True)
    df.to_csv(total_csv_path, index=False, encoding="utf-8-sig")  # utf-8-sig 解决中文乱码

    # 2. 按数据集拆分保存独立CSV
    for dataset_name in DATASET_NAMES:
        df_dataset = df[df["数据集"] == dataset_name]
        dataset_csv_path = os.path.join(config.RESULT_DIR,
                                        f"results/07_Step3_01_object_feature_separability_calculation/fisher_metrics_summary_{dataset_name}.csv")
        os.makedirs(os.path.dirname(dataset_csv_path), exist_ok=True)
        df_dataset.to_csv(dataset_csv_path, index=False, encoding="utf-8-sig")

    # 打印汇总信息
    print(f"\n总结果已保存至: {total_csv_path}")
    print(f"各数据集拆分结果已保存至: {FEATURE_CACHE_ROOT} (以 fisher_metrics_summary_ 开头的CSV文件)")
    print("\n=== 整体统计 ===")
    print(df.groupby("模型名称")["Fisher判别比(b/a)"].mean().sort_values(ascending=False))

    return df


if __name__ == "__main__":
    # 生成指标表格
    metrics_df = generate_metrics_table()

    # 可选：打印前10行结果
    print("\n=== 结果预览 ===")
    print(metrics_df.head(10))
