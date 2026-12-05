#!/usr/bin/env python3
"""
目标级 k-NN 分类计算（基于已提取的VFM特征）
============================================
加载缓存的特征文件，计算目标级 k-NN 分类指标，保存为表格
"""

import os
import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from utils.config import Config  # 复用原有配置

# 配置初始化
config = Config()
config.vfm_feature_cache_dir = config.vfm_feature_cache_dir_det

# 可配置参数
K_VALUES = [1, 3, 5, 7, 9]  # 测试不同k值
DEVICE = "cpu"  # k-NN用CPU即可
DATASET_NAMES = config.DET_CROP_IMAGE_NAMES
SPLIT_TYPES = ["train_data", "val_data"]
MODELS = config.VFM_MODELS


def load_features_and_labels(dataset_name, split_type, model_key):
    """
    加载指定数据集/划分/模型的所有目标特征和标签
    返回: features (np.ndarray), labels (np.ndarray), class_names (list)
    """
    features = []
    labels = []
    class_names = []

    # 特征缓存根路径
    feat_root = os.path.join(config.vfm_feature_cache_dir, dataset_name, model_key, split_type)
    if not os.path.exists(feat_root):
        raise FileNotFoundError(f"特征路径不存在: {feat_root}")

    # 遍历所有类别文件夹 - 添加进度条
    cls_feat_files = sorted(os.listdir(feat_root))
    for cls_idx, cls_feat_file in enumerate(tqdm(cls_feat_files, desc=f"加载{split_type}类别特征", leave=False)):
        cls_name = cls_feat_file.split("_")[0]
        cls_feat_path = os.path.join(feat_root, cls_feat_file)
        cls_feat = np.load(cls_feat_path)
        features.append(cls_feat)
        labels.append(np.ones(len(cls_feat)) * cls_idx)  # 用索引作为标签
        class_names.append(cls_name)

    # 拼接特征和标签
    features = np.concatenate(features, axis=0)
    # 对特征进行归一化
    features = features / np.linalg.norm(features, axis=1, keepdims=True)
    labels = np.concatenate(labels, axis=0).astype(int)

    return features, labels, class_names


def compute_knn_metrics(train_feat, train_label, val_feat, val_label, k, class_names):
    """
    训练k-NN并计算分类指标
    返回: 字典形式的指标结果
    """
    # 初始化k-NN分类器
    knn = KNeighborsClassifier(n_neighbors=k, metric="cosine", n_jobs=-1)
    knn.fit(train_feat, train_label)

    # 预测
    val_pred = knn.predict(val_feat)

    # 计算核心指标
    accuracy = accuracy_score(val_label, val_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        val_label, val_pred, average="weighted", zero_division=0
    )

    # 计算每类指标（可选）
    cls_metrics = precision_recall_fscore_support(
        val_label, val_pred, average=None, zero_division=0
    )
    cls_detail = {
                     f"precision_{cls}": cls_metrics[0][i] for i, cls in enumerate(class_names)
                 } | {
                     f"recall_{cls}": cls_metrics[1][i] for i, cls in enumerate(class_names)
                 } | {
                     f"f1_{cls}": cls_metrics[2][i] for i, cls in enumerate(class_names)
                 }

    # 汇总结果
    metrics = {
        "k": k,
        "accuracy": round(accuracy, 4),
        "precision_weighted": round(precision, 4),
        "recall_weighted": round(recall, 4),
        "f1_weighted": round(f1, 4)
    }
    metrics.update(cls_detail)

    return metrics


def main():
    # 初始化结果列表
    all_results = []

    # 遍历所有模型、数据集
    for model_key in tqdm(MODELS.keys(), desc="模型遍历"):
        for dataset_name in tqdm(DATASET_NAMES, desc="数据集遍历", leave=False):
            try:
                # 加载训练/验证特征
                tqdm.write(f"📌 处理 {model_key} - {dataset_name}")
                train_feat, train_label, class_names = load_features_and_labels(
                    dataset_name, "train_data", model_key
                )
                val_feat, val_label, _ = load_features_and_labels(
                    dataset_name, "val_data", model_key
                )

                # 测试不同k值 - 添加进度条
                for k in tqdm(K_VALUES, desc=f"测试k值", leave=False):
                    metrics = compute_knn_metrics(
                        train_feat, train_label, val_feat, val_label, k, class_names
                    )
                    # 补充元信息（明确指定中文列名，也可保留原英文）
                    metrics["模型"] = model_key  # 模型列
                    metrics["数据集"] = dataset_name  # 数据集列
                    metrics["num_classes"] = len(class_names)
                    metrics["train_samples"] = len(train_feat)
                    metrics["val_samples"] = len(val_feat)

                    all_results.append(metrics)

            except Exception as e:
                print(f"❌ 处理失败 {model_key}-{dataset_name}: {str(e)}")
                continue

    # 转换为DataFrame并保存 - 添加进度条
    tqdm.write("📝 整理结果并保存文件...")
    df = pd.DataFrame(all_results)

    # 调整列的顺序（可选，让模型、数据集列显示在前面）
    cols = ["模型", "数据集", "k", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted"] + \
           [col for col in df.columns if col not in ["模型", "数据集", "k", "accuracy", "precision_weighted", "recall_weighted", "f1_weighted"]]
    df = df[cols]

    # 保存为CSV（基础版）
    csv_path = os.path.join(config.RESULT_DIR, "results/07_Step3_02_object_K-NN_classification/object_level_knn_results.xlsx")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"✅ CSV结果已保存: {csv_path}")

    # 打印汇总信息
    print("\n📊 结果汇总:")
    summary = df.groupby(["模型", "k"])["accuracy"].mean().reset_index()
    summary = summary.sort_values("accuracy", ascending=False)
    print(summary.head(10))


if __name__ == "__main__":
    main()