#!/usr/bin/env python3
"""
统一线性探测评估脚本（集成真实模型特征提取）
==============================================
基于 03_MLLM_Evaluation_global.py 的真实模型调用方式，
对所有待测模型在指定数据集上进行场景分类线性探测评估。

用法：
    python 05_MLLM_Evaluation_Classification.py                       # 使用默认配置评估 AID 数据集
    python 05_MLLM_Evaluation_Classification.py --dummy               # 虚拟数据测试管线
    python 05_MLLM_Evaluation_Classification.py --epochs 20 --batch_size 64
    python 05_MLLM_Evaluation_Classification.py --feature_batch_size 32  # 控制特征提取显存占用
"""

import os
import json
import argparse
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image
from torchvision import transforms
from tqdm import tqdm  # 进度条

# 导入模型加载与特征提取的工具函数（需确保路径正确）
from libraries.RSP.rsp_model import init_rsp_model
from models.torch_model import init_transformers_model, init_timm_model, \
    init_satlas_sentinel2_model
from utils.config import Config
from utils.feature_extraction import (
    SelectiveMAEViT, dinov3_extract_features, git_rsclip_extract_features,
    init_git_rsclip_model, init_huggingface_model, init_remoteclip_model,
    init_satlas_model, remoteclip_extract_features, rsp_extract_features,
    selectiveMAE_extract_features, satlas_extract_features,
    transformers_extract_features, timm_extract_features, satlas_sentinel2_extract_features
    # 若需要 Qwen2.5-VL，可补充导入 init_qwenvl_model 和 qwenvl_extract_features
)

warnings.filterwarnings('ignore')


# ============================================================
# 配置
# ============================================================
config = Config()

# 模型权重路径（根据操作系统自动切换）
CUSTOM_CACHE_DIR = config.CUSTOM_CACHE_DIR
TORCH_WEIGHTS_PATH = config.TORCH_WEIGHTS_PATH
DATASET_DIR = config.DATASET_DIR
IMAGE_SIZE = config.IMAGE_SIZE
PATCH_SIZE = config.PATCH_SIZE
NUM_FEATURES = config.NUM_FEATURES  # 模型输出特征维度
IMAGE_MEAN = config.IMAGE_MEAN
IMAGE_STD = config.IMAGE_STD


# 所有待测模型

MODELS = config.VFM_MODELS


# ============================================================
# 工具函数（不依赖sklearn）
# ============================================================
def train_test_split_manual(indices, labels, test_size, random_seed=42):
    rng = np.random.RandomState(random_seed)
    n = len(indices)
    unique_labels = np.unique(labels)
    train_idx, test_idx = [], []
    for lbl in unique_labels:
        mask = labels == lbl
        lbl_indices = indices[mask].copy()
        rng.shuffle(lbl_indices)
        n_test = max(1, int(len(lbl_indices) * test_size))
        test_idx.extend(lbl_indices[:n_test].tolist())
        train_idx.extend(lbl_indices[n_test:].tolist())
    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def standard_scale_features(features):
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-10, 1.0, std)
    return (features - mean) / std


def generate_dummy_data(n_samples=500, n_classes=5, feature_dim=768):
    np.random.seed(config.random_seed)
    features = np.random.randn(n_samples, feature_dim).astype(np.float32)
    labels = np.random.randint(0, n_classes, n_samples)
    return features, labels


# ============================================================
# 数据集加载
# ============================================================
def load_image_paths_and_labels(dataset_path, num_images_per_class=None):
    """
    从目录加载图像路径和标签 (子文件夹名为类别名)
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
# 模型特征提取（分批处理，避免 OOM）
# ============================================================
def extract_features_for_model(model_key, model_cfg, image_paths, device,
                               batch_size=16):
    """
    根据模型配置加载模型，按 batch_size 分批提取全局特征。
    返回: np.ndarray, shape (N, feat_dim)
    """
    model_name = model_cfg["model_name"]
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
    ])

    # ---------- 1. 加载模型（只加载一次） ----------
    if "dinov3" in model_key.lower():
        model = init_huggingface_model(CUSTOM_CACHE_DIR, model_name, device)
        extract_fn = lambda imgs: dinov3_extract_features(model, imgs)
    elif "selectivemae" in model_key.lower():
        model_type = model_name.split("/")[-1].replace(".pth", "")
        weight_path = os.path.join(TORCH_WEIGHTS_PATH, model_name)
        model = SelectiveMAEViT(model_type=model_type, weight_path=weight_path,
                                image_size=IMAGE_SIZE).to(device)
        extract_fn = lambda imgs: selectiveMAE_extract_features(model, imgs)
    elif "git-rsclip" in model_key.lower():
        model, processor = init_git_rsclip_model(CUSTOM_CACHE_DIR, model_name, device)
        # Git-RSCLIP 接受路径列表，直接传递子列表
        extract_fn = lambda batch_paths: git_rsclip_extract_features(
            model, processor, batch_paths, image_size=IMAGE_SIZE, device=device)
    elif "remoteclip" in model_key.lower():
        model, preprocess = init_remoteclip_model(
            TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE,
            IMAGE_MEAN, IMAGE_STD, device)
        extract_fn = lambda batch_paths: remoteclip_extract_features(
            model, preprocess, batch_paths, IMAGE_SIZE, device)
    elif "rsp" in model_key.lower():
        model = init_rsp_model(TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: rsp_extract_features(model, imgs)
    elif "satlas" in model_key.lower():
        model = init_satlas_model(TORCH_WEIGHTS_PATH, model_name, device)
        extract_fn = lambda imgs: satlas_extract_features(model, imgs)
    elif "google-vit" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device)
    elif "facebook-convnext" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device)
    elif "microsoft-beit" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device)
    elif "microsoft-swinv2" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device)
    elif "timm-eva02" in model_key.lower() or "timm-deit3" in model_key.lower():
        model, _ = init_timm_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: timm_extract_features(model, None, imgs, model_key, device)
    elif "sentinel2_swin" in model_key.lower() or "aerial_swin" in model_key.lower():
        model, _ = init_satlas_sentinel2_model(TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE, device=device)
        extract_fn = lambda imgs: satlas_sentinel2_extract_features(model, None, imgs, model_key, device)
    else:
        raise ValueError(f"Unsupported model: {model_key}")

    # ---------- 2. 分批提取特征 ----------
    all_features = []
    n = len(image_paths)
    for start in tqdm(range(0, n, batch_size), desc=f"Extracting {model_key}", leave=False):
        end = min(start + batch_size, n)
        batch_paths = image_paths[start:end]

        with torch.no_grad():
            # 对于需要图片张量的模型，先预处理
            if "git-rsclip" in model_key.lower():
                batch_feat = extract_fn(batch_paths)
            elif "remoteclip" in model_key.lower():
                batch_feat = extract_fn(batch_paths)
            elif "google-vit" in model_key.lower():
                batch_feat = extract_fn(batch_paths)
            elif "facebook-convnext" in model_key.lower():
                batch_feat = extract_fn(batch_paths)
            elif "microsoft-beit" in model_key.lower():
                batch_feat = extract_fn(batch_paths)
            elif "microsoft-swinv2" in model_key.lower():
                batch_feat = extract_fn(batch_paths)
            else:
                images = []
                for p in batch_paths:
                    img = Image.open(p).convert('RGB')
                    img = transform(img).to(device)
                    images.append(img)
                images = torch.stack(images)
                batch_feat = extract_fn(images)

        # 统一转为 numpy 并保证为二维
        if isinstance(batch_feat, torch.Tensor):
            if batch_feat.dim() == 3:
                batch_feat = batch_feat.mean(dim=1)  # 某些 ViT 输出 (B, N, D)
            batch_feat = batch_feat.cpu().numpy()
        else:
            batch_feat = np.array(batch_feat)

        all_features.append(batch_feat)

    # ---------- 3. 拼接并 L2 归一化 ----------
    features = np.concatenate(all_features, axis=0)
    features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-8)

    # 清理模型，释放显存
    del model
    torch.cuda.empty_cache()
    return features.astype(np.float32)


# ============================================================
# 线性探测分类器
# ============================================================
class LinearProbeClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.fc = nn.Linear(input_dim, num_classes)

    def forward(self, x):
        return self.fc(x)


def train_linear_probe(train_features, train_labels, val_features, val_labels,
                       num_classes, learning_rate, epochs=10, batch_size=128,
                       weight_decay=1e-4, device='cuda'):
    input_dim = train_features.shape[1]
    train_dataset = TensorDataset(torch.from_numpy(train_features), torch.from_numpy(train_labels).long())
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_feat_tensor = torch.from_numpy(val_features).to(device)
    val_label_tensor = torch.from_numpy(val_labels).long().to(device)

    model = LinearProbeClassifier(input_dim, num_classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate,
                                weight_decay=weight_decay, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    best_val_acc = 0.0
    best_state = None
    for epoch in tqdm(range(epochs), desc=f"Epoch (lr={learning_rate:.0e})", leave=False):
        model.train()
        for batch_feat, batch_labels in train_loader:
            batch_feat, batch_labels = batch_feat.to(device), batch_labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch_feat), batch_labels)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(val_feat_tensor).argmax(dim=1)
            val_acc = (pred == val_label_tensor).float().mean().item()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_val_acc, model


def evaluate_linear_probe(model, test_features, test_labels, device='cuda'):
    model.eval()
    model.to(device)
    feat = torch.from_numpy(test_features).to(device)
    labels = torch.from_numpy(test_labels).long().to(device)
    with torch.no_grad():
        acc = (model(feat).argmax(dim=1) == labels).float().mean().item()
    return acc


# ============================================================
# 主评估流程
# ============================================================
def run_layer1_evaluation(feature_extractors, labels, class_names, config):
    num_classes = len(class_names)
    indices = np.arange(len(labels))
    train_idx, temp_idx = train_test_split_manual(indices, labels, config.val_split + config.test_split)
    val_idx, test_idx = train_test_split_manual(temp_idx, labels[temp_idx],
                                                config.test_split / (config.val_split + config.test_split))
    print(f"\n{'=' * 60}")
    print(f"Layer 1 线性探测评估")
    print(f"类别数: {num_classes} | 类别: {class_names}")
    print(f"训练: {len(train_idx)} | 验证: {len(val_idx)} | 测试: {len(test_idx)}")

    results = {}
    for model_name, features in feature_extractors.items():
        print(f"\n--- {model_name} (维度={features.shape[1]}) ---")
        feat_train = standard_scale_features(features[train_idx]).astype(np.float32)
        feat_val = standard_scale_features(features[val_idx]).astype(np.float32)
        feat_test = standard_scale_features(features[test_idx]).astype(np.float32)

        best_val, best_lr, best_model = 0.0, None, None
        for lr in tqdm(config.learning_rates, desc=f"LR sweep {model_name}", leave=False):
            val_acc, model = train_linear_probe(
                feat_train, labels[train_idx], feat_val, labels[val_idx],
                num_classes, lr, config.epochs, config.batch_size, config.weight_decay
            )
            print(f"  lr={lr:.0e}: val_acc={val_acc:.4f}")
            if val_acc > best_val:
                best_val, best_lr, best_model = val_acc, lr, model
        test_acc = evaluate_linear_probe(best_model, feat_test, labels[test_idx])
        print(f"  >>> 最佳 lr={best_lr:.0e} 测试准确率={test_acc:.4f}")
        results[model_name] = {
            'test_accuracy': test_acc, 'best_lr': best_lr,
            'best_val_acc': best_val, 'feature_dim': features.shape[1]
        }
    return results


# ============================================================
# 主函数
# ============================================================
def main(dataset_path, dataset_name):
    parser = argparse.ArgumentParser(description='统一线性探测评估')
    parser.add_argument('--epochs', type=int, default=config.epochs,
                        help='线性探测训练轮数')
    parser.add_argument('--batch_size', type=int, default=config.batch_size,
                        help='线性探测分类器训练的 batch size')
    parser.add_argument('--feature_batch_size', type=int, default=config.feature_batch_size,
                        help='特征提取时的 batch size（防止 OOM）')
    parser.add_argument('--output', type=str,
                        default=config.vfm_feature_cache_dir + './results/P1_Step1_B_VLM_zero_shot/{dataset_name}_eval_results.json')
    parser.add_argument('--dummy', action='store_true', default=False,
                        help='使用虚拟数据进行管线测试')
    args = parser.parse_args()

    # 更新配置
    config.epochs = args.epochs
    config.batch_size = args.batch_size
    config.feature_batch_size = args.feature_batch_size

    device = "cuda" if torch.cuda.is_available() else "cpu"

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    os.makedirs(config.vfm_feature_cache_dir, exist_ok=True)

    # ---- 虚拟数据模式 ----
    if args.dummy:
        print("虚拟数据模式 (测试管线)")
        n_classes = 5
        class_names = [f'class_{i}' for i in range(n_classes)]
        features_dict = {
            'Dummy_768': generate_dummy_data(500, n_classes, 768)[0],
            'Dummy_1024': generate_dummy_data(500, n_classes, 1024)[0],
        }
        labels = generate_dummy_data(500, n_classes)[1]
    else:
        # ---- 真实数据模式 ----
        print(f"加载数据集: {dataset_name} from {dataset_path}")
        image_paths, labels, class_names = load_image_paths_and_labels(dataset_path)
        print(f"共 {len(image_paths)} 张图像, {len(class_names)} 个类别")

        features_dict = {}
        for model_key, model_cfg in tqdm(MODELS.items(), desc="提取特征"):
            cache_f = os.path.join(config.vfm_feature_cache_dir, f"{model_key}_{dataset_name}_feat.npy")
            if os.path.exists(cache_f):
                feat = np.load(cache_f)
                print(f"  从缓存加载 {model_key}: {feat.shape}")
            else:
                feat = extract_features_for_model(
                    model_key, model_cfg, image_paths, device,
                    batch_size=config.feature_batch_size  # 使用全局 batch_size
                )
                np.save(cache_f, feat)
                print(f"  提取特征 {model_key}: {feat.shape} -> 已缓存")
            features_dict[model_key] = feat

    # 运行评估
    results = run_layer1_evaluation(features_dict, labels, class_names, config)

    # 输出汇总
    print(f"\n{'=' * 60}")
    print("评估结果汇总")
    print(f"{'模型':<30} {'测试准确率':>10} {'最佳LR':>10}")
    print("-" * 50)
    for name, res in sorted(results.items(), key=lambda x: -x[1]['test_accuracy']):
        print(f"{name:<30} {res['test_accuracy']:>10.4f} {res['best_lr']:>10.0e}")

    output = {
        'config': {
            'epochs': config.epochs, 'batch_size': config.batch_size,
            'feature_batch_size': config.feature_batch_size,
            'learning_rates': config.learning_rates, 'dataset': dataset_name,
            'n_classes': len(class_names), 'n_samples': len(labels)
        },
        'results': {k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()}
    }

    # 检查已有结果并合并
    if os.path.exists(args.output):
        try:
            with open(args.output, 'r', encoding='utf-8') as f:
                old_output = json.load(f)
            if 'results' in old_output and isinstance(old_output['results'], dict):
                # 合并结果：当前结果覆盖/添加旧结果
                merged_results = old_output['results'].copy()
                merged_results.update(output['results'])
                output['results'] = merged_results
                print(f"已与已有结果合并，现在共有 {len(output['results'])} 个模型的结果。")
        except Exception as e:
            print(f"读取已有结果文件失败，将重新生成: {e}")

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至: {args.output}")


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    dataset_names = config.CLS_IMAGE_NAMES
    # dataset_names = ["UCMerced_LandUse",]
    for dataset_name in dataset_names:
        dataset_root = os.path.join(DATASET_DIR, dataset_name)
        main(dataset_root, dataset_name)
