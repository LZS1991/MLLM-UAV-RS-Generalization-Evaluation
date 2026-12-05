#!/usr/bin/env python3
"""
合并train_data和val_data中同类别的特征文件
将同一模型、同一数据集、同一类别的train/val特征合并为单个文件，保存到文件夹A
"""
import os
import numpy as np
import argparse

from torchaudio.models import conformer
from tqdm import tqdm
from utils.config import Config  # 复用原代码的配置类

# 配置初始化
config = Config()


def merge_train_val_features(model_key, dataset_name, class_name, src_cache_dir, dst_dir):
    """
    合并单个类别下train_data和val_data的特征
    :param model_key: 模型名称（如dinov3、selectivemae等）
    :param dataset_name: 数据集名称
    :param class_name: 类别名称
    :param src_cache_dir: 原特征缓存根目录（对应config.vfm_feature_cache_dir）
    :param dst_dir: 合并后保存的根目录（文件夹A）
    :return: 合并后的特征数组，或None（若文件不存在）
    """
    # 构建train/val特征文件路径
    train_feat_path = os.path.join(
        src_cache_dir, dataset_name, model_key, "train_data", f"{class_name}_feat.npy"
    )
    val_feat_path = os.path.join(
        src_cache_dir, dataset_name, model_key, "val_data", f"{class_name}_feat.npy"
    )

    # 加载特征（容错：处理文件不存在的情况）
    feat_list = []
    for split_name, feat_path in [("train", train_feat_path), ("val", val_feat_path)]:
        if os.path.exists(feat_path):
            feat = np.load(feat_path)
            feat_list.append(feat)
            print(f"  加载{split_name}特征: {feat_path} | 形状: {feat.shape}")
        else:
            print(f"  警告: {split_name}特征文件不存在 - {feat_path}")

    if not feat_list:
        print(f"  跳过: {model_key}-{dataset_name}-{class_name} 无可用特征")
        return None

    # 合并特征（按行拼接，保证维度一致）
    merged_feat = np.concatenate(feat_list, axis=0)

    # 构建保存路径
    dst_feat_path = os.path.join(dst_dir, f"{class_name}_feat.npy")

    # 保存合并后的特征
    np.save(dst_feat_path, merged_feat)
    print(f"  保存合并特征: {dst_feat_path} | 合并后形状: {merged_feat.shape}")
    return merged_feat


def batch_merge_all_features(dst_dir="文件夹A", src_cache_dir=None):
    """
    批量合并所有模型、所有数据集、所有类别的train/val特征
    :param dst_dir: 合并后特征保存的根目录（默认"文件夹A"）
    :param src_cache_dir: 原特征缓存目录（默认使用config中的路径）
    """


if __name__ == "__main__":
    # 命令行参数解析（可选自定义保存目录）
    src_dir = config.vfm_feature_cache_dir_det

    # 1. 获取所有待处理的模型、数据集、类别
    # 读取所有模型
    models = config.VFM_MODELS.keys()
    # 读取所有数据集名称
    dataset_names = config.DET_CROP_IMAGE_NAMES

    # 2. 遍历所有组合进行合并
    for model_key in tqdm(models, desc="处理模型"):
        for dataset_name in tqdm(dataset_names, desc=f"处理{model_key}的数据集", leave=False):
            # 获取该数据集下的所有类别（从train_data目录读取）
            train_data_dir = os.path.join(
                src_dir, dataset_name, model_key, "train_data"
            )
            val_data_dir = os.path.join(
                src_dir, dataset_name, model_key, "val_data"
            )

            # 收集所有类别（合并train和val中的类别，避免遗漏）
            class_names = set()
            if os.path.exists(train_data_dir):
                class_names.update([
                    fname.replace("_feat.npy", "")
                    for fname in os.listdir(train_data_dir)
                    if fname.endswith("_feat.npy")
                ])
            if os.path.exists(val_data_dir):
                class_names.update([
                    fname.replace("_feat.npy", "")
                    for fname in os.listdir(val_data_dir)
                    if fname.endswith("_feat.npy")
                ])

            if not class_names:
                print(f"  警告: {model_key}-{dataset_name} 无类别数据")
                continue

            dest_dir = os.path.join(src_dir, dataset_name, model_key, "all_data")
            os.makedirs(dest_dir, exist_ok=True)

            # 3. 合并每个类别的train/val特征
            for class_name in class_names:
                merge_train_val_features(
                    model_key=model_key,
                    dataset_name=dataset_name,
                    class_name=class_name,
                    src_cache_dir=src_dir,
                    dst_dir=dest_dir
                )

            print(f"\n {dataset_name} : {model_key} 特征合并完成！合并后文件保存至: {os.path.abspath(dest_dir)}")
