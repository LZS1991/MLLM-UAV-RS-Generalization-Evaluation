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
import warnings
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm  # 进度条

# 导入模型加载与特征提取的工具函数（需确保路径正确）
from libraries.RSP.rsp_model import init_rsp_model
from models.torch_model import init_transformers_model, init_timm_model, \
    init_satlas_sentinel2_model, init_mtp_vit_model, init_satmae_pp_model
from utils.config import Config
from utils.feature_extraction import (
    SelectiveMAEViT, dinov3_extract_features, git_rsclip_extract_features,
    init_git_rsclip_model, init_huggingface_model, init_remoteclip_model,
    remoteclip_extract_features, rsp_extract_features, selectiveMAE_extract_features,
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
# 数据集加载
# ============================================================
def load_image_paths_and_labels(dataset_path):
    """
    从目录加载图像路径和标签 (子文件夹名为类别名)
    """
    imgs = [os.path.join(dataset_path, f) for f in os.listdir(dataset_path)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
    return imgs


def init_model(model_key, model_cfg, device):
    """
    根据模型配置加载模型，按 batch_size 分批提取全局特征。
    返回: np.ndarray, shape (N, feat_dim)
    """
    model_name = model_cfg["model_name"]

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
    elif "gfm" in model_key.lower():
# GFM 为 Swin-B 检查点，按官方 config 构造。
# init_rsp_model（RSP 加载器）与主干权重不匹配。
        import importlib.util as _ilu
        _fp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "revision_20261109", "common.py")
        _spec = _ilu.spec_from_file_location("_fixed_common", _fp)
        _fc = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_fc)
        model = _fc.load(model_key).model.to(device).eval()
        extract_fn = lambda imgs: rsp_extract_features(model, imgs)
    elif "google-vit" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device)
    elif "facebook-convnext" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device)
    elif "facebook-vit-mae" in model_key.lower():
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
    elif "mtp_vit" in model_key.lower():
        model, _ = init_mtp_vit_model(TORCH_WEIGHTS_PATH, model_name, device)
        model = model.to(device)
# RVSA_MTP.__init__ 仅做随机初始化，不调用自身 init_weights()，
        #       ckpt 里的权重一个都没进模型；且 drop_path_rate=0.3 必须 eval()。
        model.init_weights()
        model.eval()
        extract_fn = lambda imgs: rsp_extract_features(model, imgs)
    elif "satmaepp" in model_key.lower():
        model, _ = init_satmae_pp_model(TORCH_WEIGHTS_PATH, model_name, device)
        model = model.to(device)
        extract_fn = lambda imgs: rsp_extract_features(model, imgs)
    else:
        raise ValueError(f"Unsupported model: {model_key}")

    return model, extract_fn


# ============================================================
# 模型特征提取（分批处理，避免 OOM）
# ============================================================
def extract_features_for_model(extract_fn, model_key, image_paths, device,
                               batch_size=16):
    """
    根据模型配置加载模型，按 batch_size 分批提取全局特征。
    返回: np.ndarray, shape (N, feat_dim)
    """
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
    ])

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
            elif "facebook-vit-mae" in model_key.lower():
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

    return features.astype(np.float32)


# ============================================================
# 主函数
# ============================================================
def main(dataset_names, split_types):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(config.vfm_feature_cache_dir_det, exist_ok=True)

    for model_key, model_cfg in tqdm(MODELS.items(), desc="提取特征"):
        model, extract_fn = init_model(model_key, model_cfg, device)

        for dataset_name in dataset_names:
            for split_type in split_types:
                dataset_root = os.path.join(DATASET_DIR, dataset_name, split_type)
                # 从dataset_root中获取所有文件夹名称
                class_names = [name for name in os.listdir(dataset_root) if
                               os.path.isdir(os.path.join(dataset_root, name))]
                for class_name in class_names:
                    cls_path = os.path.join(dataset_root, class_name)
                    # ---- 真实数据模式 ----
                    print(f"加载数据集: {dataset_name} from {cls_path}")
                    image_paths = [os.path.join(cls_path, f) for f in os.listdir(cls_path)
                                   if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
                    print(f"共 {len(image_paths)} 张图像, {len(class_names)} 个类别")

                    cache_f = os.path.join(config.vfm_feature_cache_dir_det, dataset_name, model_key, split_type,
                                           f"{class_name}_feat.npy")
                    # 如果cache_f所在文件夹不存在，则创建
                    os.makedirs(os.path.dirname(cache_f), exist_ok=True)

                    if os.path.exists(cache_f):
                        feat = np.load(cache_f)
                        print(f"  从缓存加载 {model_key}: {feat.shape}")
                    else:
                        feat = extract_features_for_model(extract_fn, model_key, image_paths, device,
                                                          batch_size=config.feature_batch_size  # 使用全局 batch_size
                                                          )
                        np.save(cache_f, feat)
                        print(f"  提取特征 {model_key}: {feat.shape} -> 已缓存")
                print(f"  提取特征 {dataset_name}: {split_type} -> 已缓存")
            # 输出汇总
            print(f"\n{'=' * 60}")
            print("评估结果汇总")
            print(f"{dataset_name}处理完毕")
            print("-" * 50)

        # 清理模型，释放显存
        del model
        torch.cuda.empty_cache()

        print(f"\n{'=' * 60}")
        print("评估结果汇总")
        print(f"{model_key}处理完毕")
        print("-" * 50)


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    os.makedirs(config.vfm_feature_cache_dir_det, exist_ok=True)

    dataset_names = config.DET_CROP_IMAGE_NAMES

    split_types = ["train_data", "val_data"]

    main(dataset_names, split_types)
