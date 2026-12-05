#!/usr/bin/env python3
"""
线性分类器训练脚本（适配分类/检测特征提取结果）
==============================================
基于提取的冻结特征训练线性探测分类器，验证微调前后特征有效性
支持分类数据集（classification）和检测裁剪数据集（detection）两种特征输入
"""

import os
import argparse
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
from utils.config import Config  # 复用原特征提取的配置

warnings.filterwarnings('ignore')

# ============================================================
# 配置加载
# ============================================================
config = Config()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# 完整实现：数据加载函数（不依赖外部导入）
# ============================================================
def load_image_paths_and_labels_classification(dataset_path, num_images_per_class=None):
    """
    加载分类数据集的图像路径和标签（子文件夹名为类别名）
    完全复制自 00_Step1_VFM_classification_extraction_features.py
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


def load_image_paths_and_labels_detection(dataset_path):
    """
    加载检测数据集的图像路径（仅返回路径列表）
    完全复制自 00_Step1_VFM_detection_extraction_features.py
    """
    imgs = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
    return imgs


# ============================================================
# 线性分类器定义
# ============================================================
class LinearProbe(nn.Module):
    """单层线性分类器（线性探测）"""

    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


# ============================================================
# 工具函数：计算Top1/Topk准确率（适配类别数动态调整）
# ============================================================
def calculate_accuracy(output, target, topk=(1,)):
    """
    计算Top-k准确率（动态适配类别数）
仅默认 Top1，由调用方传入适配的 topk
    """
    with torch.no_grad():
        maxk = min(max(topk), output.size(1))  # 防止topk超过类别数
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            k = min(k, maxk)  # 确保k不超过实际类别数
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


# ============================================================
# 线性分类器训练核心函数（适配类别数动态调整Topk）
# ============================================================
def train_linear_probe(train_loader, test_loader, input_dim, num_classes,
                       lr=0.01, momentum=0.9, epochs=100, device=DEVICE):
    """
    训练线性分类器，5次重复取均值±std
根据类别数动态调整 topk，类别数<5 时仅计算 Top1，≥5 时计算 Top1+Top5

    Args:
        train_loader/test_loader: 训练/测试数据加载器
        input_dim: 特征维度
        num_classes: 类别数
        lr/momentum: 优化器参数
        epochs: 训练轮数
        device: 训练设备

    Returns:
        top1_mean, top1_std: Top1准确率均值±标准差
        top5_mean, top5_std: Top5准确率均值±标准差（类别数<5时为0,0）
    """
# 根据类别数确定 topk
    if num_classes < 5:
        topk = (1,)
        use_top5 = False
        print(f"类别数{num_classes}<5，仅计算Top1准确率")
    else:
        topk = (1, 5)
        use_top5 = True
        print(f"类别数{num_classes}≥5，计算Top1和Top5准确率")

    all_top1 = []
    all_top5 = []  # 即使不用也初始化，避免后续索引报错

    # 5次重复训练取统计结果
    for run in range(5):
        # 初始化模型/损失/优化器/调度器
        model = LinearProbe(input_dim, num_classes).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(),
                              lr=lr,
                              momentum=momentum,
                              weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_top1 = 0.0
        best_top5 = 0.0  # 类别数<5时始终为0

        # 单轮训练
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()

                output = model(x)
                loss = criterion(output, y)

                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            scheduler.step()

            # 验证阶段（每10个epoch评估一次）
            if (epoch + 1) % 10 == 0:
                model.eval()
                val_top1 = 0.0
                val_top5 = 0.0
                total = 0

                with torch.no_grad():
                    for x, y in test_loader:
                        x, y = x.to(device), y.to(device)
                        output = model(x)

                        # 计算Topk（动态适配）
                        acc_results = calculate_accuracy(output, y, topk=topk)
                        val_top1 += acc_results[0].item() * y.size(0)
                        if use_top5:
                            val_top5 += acc_results[1].item() * y.size(0)
                        total += y.size(0)

                # 计算本轮验证准确率
                epoch_top1 = val_top1 / total
                epoch_top5 = val_top5 / total if use_top5 else 0.0

                # 更新最优结果
                if epoch_top1 > best_top1:
                    best_top1 = epoch_top1
                    best_top5 = epoch_top5

        # 记录本轮最优结果
        all_top1.append(best_top1)
        all_top5.append(best_top5)
        if use_top5:
            print(f"Run {run + 1}/5 - Best Top1: {best_top1:.2f}%, Top5: {best_top5:.2f}%")
        else:
            print(f"Run {run + 1}/5 - Best Top1: {best_top1:.2f}%")

    # 计算统计结果
    top1_mean = np.mean(all_top1)
    top1_std = np.std(all_top1)

    # 类别数<5时，top5相关值设为0
    if use_top5:
        top5_mean = np.mean(all_top5)
        top5_std = np.std(all_top5)
    else:
        top5_mean = 0.0
        top5_std = 0.0

    return top1_mean, top1_std, top5_mean, top5_std


# ============================================================
# 特征加载函数：分类数据集特征
# ============================================================
def load_classification_features(model_key, dataset_name):
    """
    加载分类数据集的特征和标签
    Args:
        model_key: 模型名称（如dinov3, selectivemae）
        dataset_name: 数据集名称（如UCMerced_LandUse）
    Returns:
        features: 特征数组 (N, D)
        labels: 标签数组 (N,)
        num_classes: 类别数
    """
    # 1. 加载特征
    feat_path = os.path.join(config.vfm_feature_cache_dir_cls,
                             f"{model_key}_{dataset_name}_feat.npy")
    if not os.path.exists(feat_path):
        raise FileNotFoundError(f"分类特征文件不存在: {feat_path}")
    features = np.load(feat_path).astype(np.float32)

    # 2. 加载标签（使用本代码中实现的函数）
    dataset_path = os.path.join(config.DATASET_DIR, dataset_name)
    _, labels, class_names = load_image_paths_and_labels_classification(dataset_path)

    # 3. 验证特征和标签数量一致
    if len(features) != len(labels):
        raise ValueError(f"特征数量({len(features)})与标签数量({len(labels)})不匹配！"
                         f"请确保特征提取时使用了完整数据集。")

    return features, labels, len(class_names)


# ============================================================
# 特征加载函数：检测数据集特征
# ============================================================
def load_detection_features(model_key, dataset_name, split_type="train_data"):
    """
    加载检测裁剪数据集的特征和标签
    Args:
        model_key: 模型名称
        dataset_name: 数据集名称
        split_type: 数据划分（train_data/val_data）
    Returns:
        feats: 特征数组 (N, D)
        labels: 标签数组 (N,)
        num_classes: 类别数
    """
    feat_root = os.path.join(config.vfm_feature_cache_dir_det, dataset_name, model_key, split_type)

    if not os.path.exists(feat_root):
        raise FileNotFoundError(f"检测特征目录不存在: {feat_root}")

    # 1. 收集所有类别和特征
    all_feats = []
    all_labels = []
    class_names = []

    # 遍历所有类别文件夹
    for feat_name in sorted(os.listdir(feat_root)):
        # 将feat_name最后的_feat.npy去掉可以得到class_name
        cls_name = feat_name.split("_feat.npy")[0]
        cls_feat_path = os.path.join(feat_root, feat_name)
        if not os.path.exists(cls_feat_path):
            warnings.warn(f"检测特征文件不存在: {cls_feat_path}，跳过该类别")
            continue

        # 加载类别特征
        cls_feats = np.load(cls_feat_path).astype(np.float32)
        all_feats.append(cls_feats)
        all_labels.extend([cls_name] * len(cls_feats))
        class_names.append(cls_name)

    if not all_feats:
        raise ValueError(f"在 {feat_root} 中未找到任何有效的特征文件")

    # 2. 标签编码
    le = LabelEncoder()
    encoded_labels = le.fit_transform(all_labels)
    num_classes = len(le.classes_)

    # 3. 合并特征
    all_feats = np.concatenate(all_feats, axis=0)

    return all_feats, encoded_labels, num_classes


# ============================================================
# 数据加载器构建函数
# ============================================================
def build_dataloader(features, labels, batch_size=64, shuffle=True):
    """将numpy特征转为PyTorch DataLoader"""
    feat_tensor = torch.from_numpy(features)
    label_tensor = torch.from_numpy(labels).long()
    dataset = TensorDataset(feat_tensor, label_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ============================================================
# 主函数：训练线性分类器（分类+检测特征）
# ============================================================
def main(args):
    # 初始化结果字典
    results = {
        "classification": {},  # 分类特征训练结果
        "detection": {}  # 检测特征训练结果
    }

    # 加载所有待测模型
    MODELS = config.VFM_MODELS

    # --------------------------
    # 1. 分类数据集特征训练
    # --------------------------
    print("\n" + "=" * 80)
    print("开始处理分类数据集特征")
    print("=" * 80)

    for model_key, model_cfg in tqdm(MODELS.items(), desc="分类特征训练"):
        results["classification"][model_key] = {}

        for dataset_name in args.classification_datasets:
            try:
                print(f"\n处理 {model_key} - {dataset_name}...")

                # 加载特征和标签
                feats, labels, num_classes = load_classification_features(model_key, dataset_name)
                print(f"  加载特征: {feats.shape}, 类别数: {num_classes}")

                # 划分训练/验证集（8:2，分层抽样保证类别分布一致）
                train_feats, test_feats, train_labels, test_labels = train_test_split(
                    feats, labels, test_size=0.2, random_state=42, stratify=labels
                )

                # 构建数据加载器
                train_loader = build_dataloader(train_feats, train_labels, args.batch_size)
                test_loader = build_dataloader(test_feats, test_labels, args.batch_size, shuffle=False)

                # 训练线性分类器
                input_dim = feats.shape[1]
                top1_mean, top1_std, top5_mean, top5_std = train_linear_probe(
                    train_loader, test_loader, input_dim, num_classes,
                    lr=args.lr, momentum=args.momentum, epochs=args.epochs
                )

                # 保存结果
                results["classification"][model_key][dataset_name] = {
                    "top1_mean": round(top1_mean, 2),
                    "top1_std": round(top1_std, 2),
                    "top5_mean": round(top5_mean, 2),
                    "top5_std": round(top5_std, 2),
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "train_samples": len(train_feats),
                    "test_samples": len(test_feats)
                }

                # 打印结果
                print(f"  训练完成！")
                print(f"  Top1准确率: {top1_mean:.2f} ± {top1_std:.2f}%")
                if num_classes >=5:
                    print(f"  Top5准确率: {top5_mean:.2f} ± {top5_std:.2f}%")

            except Exception as e:
                warnings.warn(f"处理分类特征 {model_key}-{dataset_name} 失败: {str(e)}")
                continue

    # --------------------------
    # 2. 检测数据集特征训练
    # --------------------------
    print("\n" + "=" * 80)
    print("开始处理检测数据集特征")
    print("=" * 80)

    for model_key, model_cfg in tqdm(MODELS.items(), desc="检测特征训练"):
        results["detection"][model_key] = {}

        for dataset_name in args.detection_datasets:
            try:
                print(f"\n处理 {model_key} - {dataset_name}...")

                # 加载检测特征（train_data作为训练集，val_data作为测试集）
                train_feats, train_labels, num_classes = load_detection_features(
                    model_key, dataset_name, split_type="train_data"
                )
                val_feats, val_labels, _ = load_detection_features(
                    model_key, dataset_name, split_type="val_data"
                )

                print(f"  加载训练特征: {train_feats.shape}, 验证特征: {val_feats.shape}, 类别数: {num_classes}")

                # 构建数据加载器
                train_loader = build_dataloader(train_feats, train_labels, args.batch_size)
                test_loader = build_dataloader(val_feats, val_labels, args.batch_size, shuffle=False)

                # 训练线性分类器
                input_dim = train_feats.shape[1]
                top1_mean, top1_std, top5_mean, top5_std = train_linear_probe(
                    train_loader, test_loader, input_dim, num_classes,
                    lr=args.lr, momentum=args.momentum, epochs=args.epochs
                )

                # 保存结果
                results["detection"][model_key][dataset_name] = {
                    "top1_mean": round(top1_mean, 2),
                    "top1_std": round(top1_std, 2),
                    "top5_mean": round(top5_mean, 2),
                    "top5_std": round(top5_std, 2),
                    "input_dim": input_dim,
                    "num_classes": num_classes,
                    "train_samples": len(train_feats),
                    "test_samples": len(val_feats)
                }

                # 打印结果（适配top5显示）
                print(f"  训练完成！")
                print(f"  Top1准确率: {top1_mean:.2f} ± {top1_std:.2f}%")
                if num_classes >= 5:
                    print(f"  Top5准确率: {top5_mean:.2f} ± {top5_std:.2f}%")

            except Exception as e:
                warnings.warn(f"处理检测特征 {model_key}-{dataset_name} 失败: {str(e)}")
                continue

    # --------------------------
    # 3. 保存结果
    # --------------------------
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    import json
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=4)

    print(f"\n{'=' * 80}")
    print("所有训练任务完成！")
    print(f"结果已保存至: {args.output}")
    print("=" * 80)


# ============================================================
# 入口函数
# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='线性分类器训练（适配分类/检测特征）')
    # 训练参数
    parser.add_argument('--lr', type=float, default=0.01, help='学习率')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD动量')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=config.feature_batch_size, help='批次大小')

    # 数据集配置
    parser.add_argument('--classification_datasets', nargs='+',
                        default=config.CLS_IMAGE_NAMES,
                        help='分类数据集列表')
    parser.add_argument('--detection_datasets', nargs='+',
                        default=config.DET_CROP_IMAGE_NAMES,
                        help='检测数据集列表')

    # 输出配置
    parser.add_argument('--output', type=str,
                        default=os.path.join(config.RESULT_DIR, "results",
                                             "07_Step2_02_Linear_detection_fine-tuning_verification",
                                             "linear_probe_results.json"),
                        help='结果保存路径')

    args = parser.parse_args()
    main(args)