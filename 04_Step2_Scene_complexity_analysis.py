#!/usr/bin/env python3
"""
多模型多数据集 遥感场景 vs 自然场景 复杂度分析脚本
=====================================================
基于已提取的特征，批量对比多个模型在多个遥感/自然场景数据集上的复杂度指标：
1. 类别内/类别间距离比（Inter/Intra distance ratio）
2. 基于CKA的有效类别数（Effective Category Number）
3. 类别中心离散度
4. 跨模型跨数据集汇总对比

完全独立运行，无外部脚本依赖
"""

import os
import argparse
import numpy as np

from tqdm import tqdm
from utils.config import Config  # 仅复用配置文件

try:
    # 尝试导入旧版API
    from scipy.spatial.distance import pairwise_distances
except ImportError:
    # scipy 1.17+ 兼容性：使用cdist实现完全等价的功能
    from scipy.spatial.distance import cdist
    def pairwise_distances(X):
        """兼容层：pairwise_distances(X) 等价于 cdist(X, X)"""
        return cdist(X, X)

# ============================================================
# 完整内置：标签加载函数（100%复制自原特征提取代码）
# ============================================================
def load_image_paths_and_labels(dataset_path, num_images_per_class=None):
    """
    从目录加载图像路径和标签 (子文件夹名为类别名)
    完全复制自 00_Step1_VFM_classification_extraction_features.py
    保证标签顺序与特征提取时完全一致
    """
    class_names = sorted([d for d in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, d))])
    image_paths, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(dataset_path, cls)
        imgs = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
        if num_images_per_class:
            imgs = imgs[:num_images_per_class]
        image_paths.extend(imgs)
        labels.extend([idx] * len(imgs))
    return image_paths, np.array(labels), class_names


# ============================================================
# 全局配置（可根据需要调整）
# ============================================================
INTRA_SAMPLE_SIZE = 100  # 类别内距离计算的最大采样数（加速大样本计算）
RANDOM_SEED = 42  # 固定随机种子保证可复现


# ============================================================
# 核心工具函数
# ============================================================
def centering(K):
    """中心化核矩阵"""
    n = K.shape[0]
    unit = np.ones((n, n))
    I = np.eye(n)
    H = I - unit / n
    return H @ K @ H


def kernel_cka(X, Y, seed=None):
    """计算两组特征的线性核 CKA（自动采样对齐样本数）"""
    n1, n2 = X.shape[0], Y.shape[0]
    if n1 != n2:
        min_n = min(n1, n2)
        rng = np.random.RandomState(seed if seed is not None else RANDOM_SEED)
        idx1 = rng.choice(n1, min_n, replace=False)
        idx2 = rng.choice(n2, min_n, replace=False)
        X = X[idx1]
        Y = Y[idx2]

    X_kernel = X @ X.T
    Y_kernel = Y @ Y.T
    X_kernel = centering(X_kernel)
    Y_kernel = centering(Y_kernel)
    numerator = np.sum(X_kernel * Y_kernel)
    denominator = np.sqrt(np.sum(X_kernel ** 2) * np.sum(Y_kernel ** 2))
    return numerator / denominator if denominator > 1e-10 else 0.0


def effective_category_number(cka_matrix):
    """基于类别间CKA矩阵计算有效类别数（归一化互信息熵）"""
    n = cka_matrix.shape[0]
    mask = np.triu(np.ones_like(cka_matrix), k=1)
    cka_vals = cka_matrix[mask > 0]

    cka_vals = np.clip(cka_vals, 1e-10, 1.0)
    entropy = -np.sum(cka_vals * np.log(cka_vals)) / len(cka_vals)
    return np.exp(entropy)


# ============================================================
# 特征加载函数（兼容原有缓存体系）
# ============================================================
def load_features(model_key, dataset_name, config):
    """加载指定模型+数据集的预提取特征"""
    feat_path = os.path.join(config.vfm_feature_cache_dir_cls, f"{model_key}_{dataset_name}_feat.npy")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(
            f"特征文件不存在：{feat_path}\n"
            f"请先运行 00_Step1_VFM_classification_extraction_features.py 提取特征"
        )
    return np.load(feat_path).astype(np.float32)


def load_labels(dataset_name, config):
    """加载数据集标签（使用内置函数，与特征提取逻辑完全一致）"""
    dataset_path = os.path.join(config.DATASET_DIR, dataset_name)
    _, labels, _ = load_image_paths_and_labels(dataset_path)
    return np.array(labels)


# ============================================================
# 单个数据集复杂度分析函数
# ============================================================
def analyze_single_dataset(model_key, dataset_name, config):
    """分析单个模型在单个数据集上的复杂度指标"""
    # 加载特征和标签
    features = load_features(model_key, dataset_name, config)
    labels = load_labels(dataset_name, config)
    unique_classes = np.unique(labels)
    n_classes = len(unique_classes)

    # 验证特征与标签数量一致
    if len(features) != len(labels):
        raise ValueError(
            f"特征数量({len(features)})与标签数量({len(labels)})不匹配！\n"
            f"请确保特征提取时使用了完整数据集且标签加载逻辑一致。"
        )

    # 初始化结果容器
    intra_dists = []
    class_centers = []

    # 计算类别内距离和类别中心（采样加速）
    np.random.seed(RANDOM_SEED)
    for c in unique_classes:
        class_feats = features[labels == c]
        # 大样本采样加速
        if len(class_feats) > INTRA_SAMPLE_SIZE:
            sample_idx = np.random.choice(len(class_feats), INTRA_SAMPLE_SIZE, replace=False)
            class_feats = class_feats[sample_idx]

        intra_dist = pairwise_distances(class_feats).mean()
        intra_dists.append(intra_dist)
        class_centers.append(class_feats.mean(axis=0))

    # 计算类别间中心距离
    class_centers = np.array(class_centers)
    inter_dists = []
    for i in range(n_classes):
        for j in range(i + 1, n_classes):
            inter_dist = np.linalg.norm(class_centers[i] - class_centers[j])
            inter_dists.append(inter_dist)

    # 计算距离比
    mean_intra = np.mean(intra_dists)
    mean_inter = np.mean(inter_dists)
    inter_intra_ratio = mean_inter / mean_intra if mean_intra > 1e-10 else np.inf

    # 计算CKA矩阵（优化：只计算上三角）
    cka_matrix = np.zeros((n_classes, n_classes))
    for i in range(n_classes):
        feats1 = features[labels == unique_classes[i]]
        for j in range(i, n_classes):
            feats2 = features[labels == unique_classes[j]]
            # 对称性种子：无论先取 i 还是 j，种子相同
            seed = RANDOM_SEED + min(i, j) * 1000 + max(i, j)
            cka_val = kernel_cka(feats1, feats2, seed=seed)
            cka_matrix[i, j] = cka_val
            cka_matrix[j, i] = cka_val

    ecn = effective_category_number(cka_matrix)
    center_std = np.std(class_centers, axis=0).mean()

    # 返回结构化结果
    return {
        "dataset_name": dataset_name,
        "n_classes": n_classes,
        "n_samples": len(features),
        "mean_intra_distance": float(mean_intra),
        "mean_inter_distance": float(mean_inter),
        "inter_intra_ratio": float(inter_intra_ratio),
        "effective_category_number": float(ecn),
        "center_std": float(center_std),
        "cka_matrix": cka_matrix.tolist()  # 转为列表方便JSON序列化
    }


# ============================================================
# 单个模型全数据集分析函数
# ============================================================
def analyze_single_model(model_key, config, remote_datasets, natural_datasets):
    """分析单个模型在所有指定数据集上的复杂度"""
    model_results = {
        "遥感场景": {},
        "自然场景": {}
    }

    # 分析遥感场景数据集
    for dataset_name in tqdm(remote_datasets, desc=f"[{model_key}] 遥感数据集", leave=False):
        try:
            result = analyze_single_dataset(model_key, dataset_name, config)
            model_results["遥感场景"][dataset_name] = result
        except Exception as e:
            tqdm.write(f"⚠️  [{model_key}] 遥感数据集 {dataset_name} 分析失败: {str(e)}")
            model_results["遥感场景"][dataset_name] = None

    # 分析自然场景数据集
    for dataset_name in tqdm(natural_datasets, desc=f"[{model_key}] 自然场景数据集", leave=False):
        try:
            result = analyze_single_dataset(model_key, dataset_name, config)
            model_results["自然场景"][dataset_name] = result
        except Exception as e:
            tqdm.write(f"⚠️  [{model_key}] 自然场景数据集 {dataset_name} 分析失败: {str(e)}")
            model_results["自然场景"][dataset_name] = None

    return model_results


# ============================================================
# 结果保存与汇总函数
# ============================================================
def save_all_results(all_results, save_path):
    """保存所有模型的分析结果为JSON文件"""
    import json
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=4, ensure_ascii=False)
    tqdm.write(f"\n✅ 所有结果已保存至: {save_path}")


def generate_summary_table(all_results):
    """生成跨模型跨数据集的汇总对比表"""
    import pandas as pd

    summary_rows = []
    for model_key, model_data in all_results.items():
        # 计算该模型遥感场景的平均指标
        remote_valid = [v for v in model_data["遥感场景"].values() if v is not None]
        if remote_valid:
            remote_avg_ratio = np.mean([d["inter_intra_ratio"] for d in remote_valid])
            remote_avg_ecn = np.mean([d["effective_category_number"] for d in remote_valid])
            remote_avg_intra = np.mean([d["mean_intra_distance"] for d in remote_valid])
            remote_avg_inter = np.mean([d["mean_inter_distance"] for d in remote_valid])
        else:
            remote_avg_ratio = remote_avg_ecn = remote_avg_intra = remote_avg_inter = np.nan

        # 计算该模型自然场景的平均指标
        natural_valid = [v for v in model_data["自然场景"].values() if v is not None]
        if natural_valid:
            natural_avg_ratio = np.mean([d["inter_intra_ratio"] for d in natural_valid])
            natural_avg_ecn = np.mean([d["effective_category_number"] for d in natural_valid])
            natural_avg_intra = np.mean([d["mean_intra_distance"] for d in natural_valid])
            natural_avg_inter = np.mean([d["mean_inter_distance"] for d in natural_valid])
        else:
            natural_avg_ratio = natural_avg_ecn = natural_avg_intra = natural_avg_inter = np.nan

        # 添加汇总行
        summary_rows.append({
            "模型名称": model_key,
            "遥感场景_平均距离比": round(remote_avg_ratio, 4),
            "遥感场景_平均有效类别数": round(remote_avg_ecn, 4),
            "遥感场景_平均类内距离": round(remote_avg_intra, 4),
            "遥感场景_平均类间距离": round(remote_avg_inter, 4),
            "自然场景_平均距离比": round(natural_avg_ratio, 4),
            "自然场景_平均有效类别数": round(natural_avg_ecn, 4),
            "自然场景_平均类内距离": round(natural_avg_intra, 4),
            "自然场景_平均类间距离": round(natural_avg_inter, 4),
            "距离比差异(遥感-自然)": round(remote_avg_ratio - natural_avg_ratio, 4)
        })

    return pd.DataFrame(summary_rows)


# ============================================================
# 主函数（批量处理入口）
# ============================================================
def main():
    np.random.seed(RANDOM_SEED)
    config = Config()
    rs_dataset_names = config.CLS_IMAGE_NAMES
    nature_dataset_names = config.NATURAL_IMAGE_NAMES
    MODELS = config.VFM_MODELS
    save_json = os.path.join(config.RESULT_DIR, "results", "04_Step2_Scene_complexity_analysis", "scene_complexity_all_models.json")
    save_csv = os.path.join(config.RESULT_DIR, "results", "04_Step2_Scene_complexity_analysis", "scene_complexity_summary.csv")
    os.makedirs(os.path.dirname(save_json), exist_ok=True)
    os.makedirs(os.path.dirname(save_csv), exist_ok=True)

    # 批量分析所有模型
    all_results = {}
    tqdm.write("=" * 80)
    tqdm.write(
        f"开始批量分析 {len(MODELS)} 个模型，共 {len(rs_dataset_names)} 个遥感数据集 + {len(nature_dataset_names)} 个自然场景数据集")
    tqdm.write("=" * 80)

    for model_key, model_cfg in tqdm(MODELS.items(), desc="整体进度", position=0):
        tqdm.write(f"\n📊 开始分析模型: {model_key}")
        model_results = analyze_single_model(
            model_key=model_key,
            config=config,
            remote_datasets=rs_dataset_names,
            natural_datasets=nature_dataset_names
        )
        all_results[model_key] = model_results

        # 打印单个模型的快速汇总
        remote_valid = [v for v in model_results["遥感场景"].values() if v is not None]
        natural_valid = [v for v in model_results["自然场景"].values() if v is not None]
        if remote_valid and natural_valid:
            remote_avg_ratio = np.mean([d["inter_intra_ratio"] for d in remote_valid])
            natural_avg_ratio = np.mean([d["inter_intra_ratio"] for d in natural_valid])
            tqdm.write(
                f"✅ {model_key} 分析完成 | 遥感平均距离比: {remote_avg_ratio:.4f} | 自然平均距离比: {natural_avg_ratio:.4f}")

    # 保存完整结果
    save_all_results(all_results, save_json)

    # 生成并保存汇总表
    summary_df = generate_summary_table(all_results)
    summary_df.to_csv(save_csv, index=False, float_format='%.4f')
    tqdm.write(f"\n📈 汇总表已保存至: {save_csv}")

    # 打印最终汇总对比
    tqdm.write("\n" + "=" * 80)
    tqdm.write("最终汇总对比（核心指标：类别间/类别内距离比）")
    tqdm.write("=" * 80)
    print(summary_df[["模型名称", "遥感场景_平均距离比", "自然场景_平均距离比", "距离比差异(遥感-自然)"]].to_string(
        index=False))
    tqdm.write("=" * 80)


if __name__ == '__main__':
    main()
