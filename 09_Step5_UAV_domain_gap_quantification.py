#!/usr/bin/env python3
"""
UAV Domain Gap量化与场景复杂度分析脚本
==============================================
基于已提取的RS/自然场景/ UAV特征，通过MMD²计算Domain Gap，分析UAV与预训练域的差异
"""

import os
import argparse
import warnings
import numpy as np
import torch
import json
import pandas as pd  # 新增：用于CSV保存
from scipy.spatial.distance import cdist
from sklearn.metrics.pairwise import rbf_kernel
from tqdm import tqdm
from utils.config import Config  # 复用原有配置类

warnings.filterwarnings('ignore')

# ============================================================
# 配置加载
# ============================================================
config = Config()
CUSTOM_CACHE_DIR = config.CUSTOM_CACHE_DIR
DATASET_DIR = config.DATASET_DIR
VFM_FEATURE_CACHE_DET = config.vfm_feature_cache_dir_det  # UAV特征缓存路径
VFM_FEATURE_CACHE_CLS = config.vfm_feature_cache_dir_cls  # 分类场景特征缓存路径


# ============================================================
# 核心工具函数：MMD²（最大均值差异）计算（Domain Gap量化核心）
# ============================================================
def compute_mmd2(X, Y, sigma=None):
    """
    计算高斯核下的MMD²（Maximum Mean Discrepancy），量化两个分布的域差异
    :param X: 样本集1, shape (n_samples_x, feat_dim)
    :param Y: 样本集2, shape (n_samples_y, feat_dim)
    :param sigma: 高斯核带宽（None则自动计算中位数距离）
    :return: mmd2: MMD²值（越大表示域差异越大）
    """
    # 自动计算高斯核带宽（中位数启发式）
    if sigma is None:
        all_distances = cdist(X, Y, 'euclidean')
        sigma = np.median(all_distances)

    # 计算核矩阵
    K_xx = rbf_kernel(X, X, gamma=1 / (2 * sigma ** 2))
    K_yy = rbf_kernel(Y, Y, gamma=1 / (2 * sigma ** 2))
    K_xy = rbf_kernel(X, Y, gamma=1 / (2 * sigma ** 2))

    # 计算MMD²
    n = X.shape[0]
    m = Y.shape[0]
    mmd2 = (np.sum(K_xx) / (n * n)
            + np.sum(K_yy) / (m * m)
            - 2 * np.sum(K_xy) / (n * m))
    return mmd2


# ============================================================
# 特征加载函数：适配现有缓存结构
# ============================================================
def load_dataset_features(model_key, dataset_type, dataset_name, split_type="all_data"):
    """
    加载指定模型、数据集的特征
    :param model_key: 模型名称（如dinov3、git-rsclip等）
    :param dataset_type: 数据集类型（rs/natural/uav）
    :param dataset_name: 数据集名称（如AID/ImageNet/VisDrone）
    :param split_type: 数据划分（train_data/val_data）
    :return: 合并后的特征矩阵, shape (N, feat_dim)
    """
    all_feats = []
    if dataset_type == "uav":
        # UAV特征路径（对应detection_extraction_features的缓存结构）
        feat_root = os.path.join(VFM_FEATURE_CACHE_DET, dataset_name, model_key, split_type)
        # 遍历UAV数据集的类别文件夹
        for feat_name in os.listdir(feat_root):
            # 从feat_name中剔除_feat.npy，获取cls_name
            cls_name = feat_name.split("_feat.npy")[0]
            cls_feat_path = os.path.join(feat_root, feat_name)
            if os.path.exists(cls_feat_path):
                feats = np.load(cls_feat_path)
                all_feats.append(feats)
    else:
        # RS/自然场景特征路径（对应classification_extraction_features的缓存结构）
        feat_path = os.path.join(VFM_FEATURE_CACHE_CLS, f"{model_key}_{dataset_name}_feat.npy")
        if os.path.exists(feat_path):
            all_feats.append(np.load(feat_path))

    if not all_feats:
        raise FileNotFoundError(f"未找到{model_key}在{dataset_name}的特征文件")

    # 合并所有特征并返回
    combined_feats = np.concatenate(all_feats, axis=0)
    # 随机采样（可选，平衡样本数量，避免计算量过大）
    max_samples = min(5000, len(combined_feats))  # 限制最大样本数
    np.random.seed(42)
    combined_feats = combined_feats[np.random.choice(len(combined_feats), max_samples, replace=False)]
    return combined_feats


# ============================================================
# 核心分析函数：UAV Domain Gap量化 + 场景复杂度分析（支持多UAV数据集）
# ============================================================
def uav_domain_gap_analysis(models, rs_dataset_names, nature_dataset_names,
                            uav_dataset_names, output_path):
    """
    量化所有UAV数据集相对于RS/自然场景的Domain Gap，分析场景复杂度
    :param models: 待分析的模型列表（如config.VFM_MODELS）
    :param rs_dataset_names: RS数据集列表
    :param nature_dataset_names: 自然场景数据集列表
    :param uav_dataset_names: 所有无人机数据集列表
    :param output_path: 结果保存路径（csv）
    :return: 结果DataFrame
    """
    # 初始化结果列表（每行存储一个模型+一个UAV数据集的所有指标）
    result_rows = []

    for model_key, model_cfg in tqdm(models.items(), desc="Domain Gap分析"):
# 遍历所有无人机数据集（多数据集）
        for uav_dataset in uav_dataset_names:
            row = {
                "model": model_key,
                "uav_dataset": uav_dataset
            }

            try:
                # 1. 加载当前UAV数据集特征
                uav_feats = load_dataset_features(
                    model_key=model_key,
                    dataset_type="uav",
                    dataset_name=uav_dataset
                )
            except FileNotFoundError as e:
                print(f"警告: {e}，跳过该UAV数据集")
                continue

            # 2. 计算RS→当前UAV的Domain Gap（MMD²）
            rs_gaps = []
            for rs_dataset in rs_dataset_names:
                try:
                    rs_feats = load_dataset_features(
                        model_key=model_key,
                        dataset_type="rs",
                        dataset_name=rs_dataset
                    )
                    mmd2_rs = compute_mmd2(rs_feats, uav_feats)
                    rs_gaps.append(mmd2_rs)
                    row[f"rs_{rs_dataset}_mmd2"] = float(mmd2_rs)
                except FileNotFoundError as e:
                    print(f"警告: {e}，跳过该RS数据集")
                    row[f"rs_{rs_dataset}_mmd2"] = np.nan
                    continue
            row["rs_avg_mmd2"] = float(np.nanmean(rs_gaps)) if rs_gaps else np.nan

            # 3. 计算自然场景→当前UAV的Domain Gap（MMD²）
            natural_gaps = []
            for natural_dataset in nature_dataset_names:
                try:
                    natural_feats = load_dataset_features(
                        model_key=model_key,
                        dataset_type="natural",
                        dataset_name=natural_dataset
                    )
                    mmd2_natural = compute_mmd2(natural_feats, uav_feats)
                    natural_gaps.append(mmd2_natural)
                    row[f"natural_{natural_dataset}_mmd2"] = float(mmd2_natural)
                except FileNotFoundError as e:
                    print(f"警告: {e}，跳过该自然场景数据集")
                    row[f"natural_{natural_dataset}_mmd2"] = np.nan
                    continue
            row["natural_avg_mmd2"] = float(np.nanmean(natural_gaps)) if natural_gaps else np.nan

            # 4. 场景复杂度分析：判断哪个预训练域更接近当前UAV数据集
            if not np.isnan(row["rs_avg_mmd2"]) and not np.isnan(row["natural_avg_mmd2"]):
                row["closer_domain"] = "rs" if row["rs_avg_mmd2"] < row["natural_avg_mmd2"] else "natural"
                row["gap_ratio(rs/natural)"] = float(row["rs_avg_mmd2"] / row["natural_avg_mmd2"])
            else:
                row["closer_domain"] = np.nan
                row["gap_ratio(rs/natural)"] = np.nan

            # 5. 场景复杂度指标：Domain Gap绝对值（平均）
            all_gaps = []
            all_gaps.extend([v for k, v in row.items() if k.startswith("rs_") and k.endswith("_mmd2") and not np.isnan(v)])
            all_gaps.extend([v for k, v in row.items() if k.startswith("natural_") and k.endswith("_mmd2") and not np.isnan(v)])
            row["uav_domain_gap_score"] = float(np.mean(all_gaps)) if all_gaps else np.nan

            # 将当前行加入结果列表
            result_rows.append(row)

    # 转换为DataFrame并保存为CSV
    result_df = pd.DataFrame(result_rows)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\nDomain Gap分析结果已保存至: {output_path}")

    # 打印汇总分析
    print("\n=== UAV Domain Gap 汇总分析 ===")
    for _, row in result_df.iterrows():
        if not np.isnan(row["rs_avg_mmd2"]) and not np.isnan(row["natural_avg_mmd2"]):
            print(f"\n模型: {row['model']} | UAV数据集: {row['uav_dataset']}")
            print(f"  RS→UAV平均MMD²: {row['rs_avg_mmd2']:.6f}")
            print(f"  自然场景→UAV平均MMD²: {row['natural_avg_mmd2']:.6f}")
            print(f"  更接近UAV的预训练域: {row['closer_domain']}")
            print(f"  UAV场景复杂度得分: {row['uav_domain_gap_score']:.6f}")

    return result_df


# ============================================================
# 主函数：整合特征提取校验 + Domain Gap分析
# ============================================================
def main():
# 1. 路径初始化（CSV 输出）
    output_csv = os.path.join(config.RESULT_DIR, "results", "09_Step5_UAV_domain_gap_quantification",
                               "uav_domain_gap_analysis.csv")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    # 2. 特征存在性检查（可选）
    print("=== 特征文件存在性检查 ===")
    rs_dataset_names = config.CLS_IMAGE_NAMES
    nature_dataset_names = config.NATURAL_IMAGE_NAMES
    uav_dataset_names = config.DET_CROP_IMAGE_NAMES  # 所有无人机数据集

    check_datasets = rs_dataset_names + nature_dataset_names + uav_dataset_names
    for model_key in config.VFM_MODELS.keys():
        for ds in check_datasets:
            try:
                if ds in uav_dataset_names:
                    load_dataset_features(model_key, "uav", ds)
                elif ds in rs_dataset_names:
                    load_dataset_features(model_key, "rs", ds)
                else:
                    load_dataset_features(model_key, "natural", ds)
                print(f"✓ {model_key} - {ds}: 特征文件存在")
            except FileNotFoundError:
                print(f"✗ {model_key} - {ds}: 特征文件缺失，请先运行特征提取脚本")
                return

    # 3. 执行UAV Domain Gap分析（传入所有无人机数据集）
    print("\n=== 开始UAV Domain Gap量化分析 ===")
    uav_domain_gap_analysis(
        models=config.VFM_MODELS,
        rs_dataset_names=rs_dataset_names,
        nature_dataset_names=nature_dataset_names,
        uav_dataset_names=uav_dataset_names,  # 传入所有UAV数据集
        output_path=output_csv
    )


# ============================================================
# 入口函数
# ============================================================
if __name__ == '__main__':
    main()