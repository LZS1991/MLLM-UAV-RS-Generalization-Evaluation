# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
Linear-probe evaluation with real model feature extraction.

Usage:
    python 05_MLLM_Evaluation_Classification.py
    python 05_MLLM_Evaluation_Classification.py --dummy
    python 05_MLLM_Evaluation_Classification.py --epochs 20 --batch_size 64
    python 05_MLLM_Evaluation_Classification.py --feature_batch_size 32
"""
from result_saver import save_both
import os
import pickle
import warnings
from collections import defaultdict
import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from huggingface_model import init_huggingface_model, init_git_rsclip_model
# Import model-loading and feature-extraction utilities
from libraries.RSP.rsp_model import init_rsp_model
from models.torch_model import init_transformers_model, init_timm_model, \
    init_satlas_sentinel2_model, init_mtp_vit_model, init_satmae_pp_model, SelectiveMAEViT
from open_clip_model import init_remoteclip_model
from utils.attention_process import compute_attention_distance, compute_attention_entropy
from utils.config import Config, PRIMARY
from utils.feature_attention_extraction import (
    dinov3_extract_features, git_rsclip_extract_features,
    remoteclip_extract_features, rsp_extract_features, selectiveMAE_extract_features,
    transformers_extract_features, timm_extract_features, satlas_sentinel2_extract_features
    # For Qwen2.5-VL, import init_qwenvl_model and qwenvl_extract_features
)
warnings.filterwarnings('ignore')
# ============================================================
# Configuration
# ============================================================
config = Config()
# Model weight path (switched by OS)
CUSTOM_CACHE_DIR = config.CUSTOM_CACHE_DIR
TORCH_WEIGHTS_PATH = config.TORCH_WEIGHTS_PATH
DATASET_DIR = config.DATASET_DIR
IMAGE_SIZE = config.IMAGE_SIZE
PATCH_SIZE = config.PATCH_SIZE
NUM_FEATURES = config.NUM_FEATURES  # 模型输出特征维度
IMAGE_MEAN = config.IMAGE_MEAN
IMAGE_STD = config.IMAGE_STD
def save_metrics_to_npz(metrics, filepath):
    """
    Save layer_metrics (defaultdict) to an .npz file.
    Keys follow layer{idx}_{suffix}.
    """
    npz_dict = {}
    for layer_idx, layer_data in metrics.items():
        npz_dict[f"layer{layer_idx}_ad"] = np.array(layer_data["attention_distance"])
        npz_dict[f"layer{layer_idx}_ae"] = np.array(layer_data["attention_entropy"])
        npz_dict[f"layer{layer_idx}_gh"] = np.array(layer_data["global_head_ratio"])
    np.savez_compressed(filepath, **npz_dict)  # 压缩存储，节省空间
def load_metrics_from_npz(filepath):
    """
    Restore layer_metrics from an .npz file as a defaultdict.
    """
    data = np.load(filepath)
    metrics = defaultdict(lambda: {
        "attention_distance": [],
        "attention_entropy": [],
        "global_head_ratio": []
    })
    for key in data.keys():
        # Key format: layer0_ad, layer0_ae, ...
        parts = key.split("_")
        if len(parts) < 2:
            continue
        layer_str, suffix = parts[0], "_".join(parts[1:])  # 处理可能的多个下划线
        try:
            layer_idx = int(layer_str.replace("layer", ""))
        except ValueError:
            continue
        if suffix == "ad":
            metrics[layer_idx]["attention_distance"] = data[key].tolist()
        elif suffix == "ae":
            metrics[layer_idx]["attention_entropy"] = data[key].tolist()
        elif suffix == "gh":
            metrics[layer_idx]["global_head_ratio"] = data[key].tolist()
    return metrics
def standard_scale_features(features):
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-10, 1.0, std)
    return (features - mean) / std
# ============================================================
# Dataset loading
# ============================================================
def load_image_paths_and_labels(dataset_path, num_images_per_class=None):
    """
    Load image paths and labels from a directory (subfolders are class names).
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
# Model feature extraction (batched to avoid OOM)
# ============================================================
def init_model(model_key, model_cfg, device):
    """
    Load a model from configuration and extract global features in batches.
    Returns an np.ndarray of shape (N, feat_dim).
    """
    model_name = model_cfg["model_name"]
    # ---------- 1. Load model (once) ----------
    if "dinov3" in model_key.lower():
        model = init_huggingface_model(CUSTOM_CACHE_DIR, model_name, device)
        extract_fn = lambda imgs: dinov3_extract_features(model, imgs)
    elif "selectivemae" in model_key.lower():
        model_type = model_name.split("/")[-1].replace(".pth", "")
        weight_path = os.path.join(TORCH_WEIGHTS_PATH, model_name)
        # Disable fused attention to expose softmax nodes
        timm.layers.set_fused_attn(False)
        model = SelectiveMAEViT(model_type=model_type, weight_path=weight_path,
                                image_size=IMAGE_SIZE).to(device)
        extract_fn = lambda imgs: selectiveMAE_extract_features(model, imgs)
    elif "git-rsclip" in model_key.lower():
        model, processor = init_git_rsclip_model(CUSTOM_CACHE_DIR, model_name, device)
        # Git-RSCLIP accepts a list of paths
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
        model = init_rsp_model(TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE, device)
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
        extract_fn = lambda imgs: rsp_extract_features(model, imgs)
    elif "satmaepp" in model_key.lower():
        model, _ = init_satmae_pp_model(TORCH_WEIGHTS_PATH, model_name, device)
        model = model.to(device)
        extract_fn = lambda imgs: rsp_extract_features(model, imgs)
    else:
        raise ValueError(f"Unsupported model: {model_key}")
    return model, extract_fn
def extract_attention_for_model(extract_fn, model_key,
                                attention_pattern,
                                patch_size,
                                image_size,
                                image_paths,
                                device,
                                batch_size=16):
    """
    Load a model from configuration and extract global features in batches.
    Returns an np.ndarray of shape (N, feat_dim).
    """
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
    ])
    layer_metrics = defaultdict(lambda: {
        'attention_distance': [],
        'attention_entropy': [],
        'global_head_ratio': []
    })
    # ---------- 2. Extract features in batches ----------
    all_features = []
    n = len(image_paths)
# Inner progress bar at position 1, leave=False
    for start in tqdm(range(0, n, batch_size), desc=f"Extracting {model_key}", leave=False, position=1):
        end = min(start + batch_size, n)
        batch_paths = image_paths[start:end]
        with torch.no_grad():
            # Preprocess models that require image tensors
            if "git-rsclip" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            elif "remoteclip" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            elif "google-vit" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            elif "facebook-convnext" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            elif "microsoft-beit" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            elif "microsoft-swinv2" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            elif "facebook-vit-mae" in model_key.lower():
                all_attentions = extract_fn(batch_paths)
            else:
                images = []
                for p in batch_paths:
                    img = Image.open(p).convert('RGB')
                    img = transform(img).to(device)
                    images.append(img)
                images = torch.stack(images)
                all_attentions = extract_fn(images)
        for layer_idx, attn in enumerate(all_attentions):
            B, H, _, _ = attn.shape
            # Take CLS token rows, excluding CLS itself
            cls_attn = attn[:, :, 0, 1:].cpu().numpy()  # (B, H, N)
            # (1) Attention distance
            grid_size = image_size // patch_size
            ad = compute_attention_distance(cls_attn, patch_size, grid_size)
            layer_metrics[layer_idx]['attention_distance'].extend(ad.flatten().tolist())
            # (2) Attention entropy
            ae = compute_attention_entropy(cls_attn)
            layer_metrics[layer_idx]['attention_entropy'].extend(ae.flatten().tolist())
            # (3) Global-head ratio: heads with AD above the head-level threshold
            ad_mean_per_head = ad.mean(axis=0)  # (H,) 平均每个batch
            threshold = grid_size * 0.4  # 经验阈值：超过40%半径的为全局头
            gh_ratio = (ad_mean_per_head > threshold).mean()
            layer_metrics[layer_idx]['global_head_ratio'].append(gh_ratio)
# Remove redundant empty print statements
    return layer_metrics
def aggregate_and_plot(model_metrics_dict, dataset_names, models, save_dir):
    """
    Aggregate attention metrics for all models and generate figures per dataset.

    Args:
        model_metrics_dict: {f"{model_key}_{dataset_name}": layer_metrics}.
        dataset_names: list of dataset names.
        models: model configuration (used for the name list).
        save_dir: figure output directory.
    """
    # Keywords for natural-scene and RS models used in grouped plots
    natural_model_keywords = ['dinov3-vit-base', 'google-vit-base', 'microsoft-beit-base']
    rs_model_keywords = ['dinov3-vit-large-sat', 'selectivemae']  # 可根据实际调整
    # Choose DINOv3-Base as the reference model for Cohen's d
    baseline_model_keyword = 'dinov3-vit-base'
    # ---------- Process dataset by dataset ----------
    for dataset_name in dataset_names:
        # Extract entries for the current dataset from model_metrics_dict
        dataset_metrics = {}
        for key, metrics in model_metrics_dict.items():
            if key.endswith(f"_{dataset_name}"):
                model_key = key[:-len(f"_{dataset_name}")]  # 还原原始模型key
                dataset_metrics[model_key] = metrics
        if not dataset_metrics:
            continue
        # ----- Aggregate metrics into a DataFrame -----
        rows = []
        for model_key, layer_metrics in dataset_metrics.items():
            for layer_idx in sorted(layer_metrics.keys()):
                ad_vals = layer_metrics[layer_idx]['attention_distance']
                ae_vals = layer_metrics[layer_idx]['attention_entropy']
                gh_vals = layer_metrics[layer_idx]['global_head_ratio']
                rows.append({
                    'model': model_key,
                    'layer': layer_idx,
                    'AD_mean': np.mean(ad_vals),
                    'AD_std': np.std(ad_vals),
                    'AE_mean': np.mean(ae_vals),
                    'AE_std': np.std(ae_vals),
                    'GH_ratio_mean': np.mean(gh_vals),
                    'GH_ratio_std': np.std(gh_vals),
                })
        df = pd.DataFrame(rows)
        # Save CSV per dataset
        csv_path = os.path.join(save_dir, f'attention_metrics_{dataset_name}.csv')
        df.to_csv(csv_path, index=False)
        tqdm.write(f"Saved: {csv_path}")  # 修改点3：用tqdm.write替代print
        # ===== Fig. S8.2a: attention distance vs. layer depth =====
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        # Left panel: DINOv3 series (models containing 'dinov3')
        for model_key in df['model'].unique():
            if 'dinov3' in model_key.lower():
                md = df[df['model'] == model_key]
                ax1.plot(md['layer'], md['AD_mean'], '-o', label=model_key, linewidth=2)
        ax1.set_title(f'DINOv3 Series - {dataset_name}')
        ax1.set_xlabel('Layer Index')
        ax1.set_ylabel('Mean Attention Distance (patch-grid units)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        # Right panel: natural-scene vs. RS models
        colors = {'natural': PRIMARY[0], 'rs': PRIMARY[3]}
        for model_key in df['model'].unique():
            md = df[df['model'] == model_key]
            if any(kw in model_key.lower() for kw in natural_model_keywords):
                label = f"Natural: {model_key}"
                color = colors['natural']
            elif any(kw in model_key.lower() for kw in rs_model_keywords):
                label = f"RS: {model_key}"
                color = colors['rs']
            else:
                continue  # 其他模型不画在右图
            ax2.plot(md['layer'], md['AD_mean'], '-o', color=color,
                     alpha=0.6, linewidth=1.5, label=label)
        ax2.set_title(f'Natural vs RS Domain - {dataset_name}')
        ax2.set_xlabel('Layer Index')
        ax2.set_ylabel('Mean Attention Distance')
        ax2.legend(fontsize=7)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        fig_path = os.path.join(save_dir, f'Fig_S8_2a_AttentionDistance_{dataset_name}.png')
        save_both(plt, fig_path, dpi=600)
        plt.close()
        tqdm.write(f"Saved: {fig_path}")  # 修改点3：用tqdm.write替代print
        # ===== Fig. S8.2b: attention entropy =====
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        # Left panel: DINOv3 series
        for model_key in df['model'].unique():
            if 'dinov3' in model_key.lower():
                md = df[df['model'] == model_key]
                ax1.plot(md['layer'], md['AE_mean'], '-o', label=model_key, linewidth=2)
        ax1.set_title(f'DINOv3 Series - {dataset_name}')
        ax1.set_xlabel('Layer Index')
        ax1.set_ylabel('Mean Attention Entropy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        # Right panel: natural vs. remote sensing
        for model_key in df['model'].unique():
            md = df[df['model'] == model_key]
            if any(kw in model_key.lower() for kw in natural_model_keywords):
                label = f"Natural: {model_key}"
                color = colors['natural']
            elif any(kw in model_key.lower() for kw in rs_model_keywords):
                label = f"RS: {model_key}"
                color = colors['rs']
            else:
                continue
            ax2.plot(md['layer'], md['AE_mean'], '-o', color=color,
                     alpha=0.6, linewidth=1.5, label=label)
        ax2.set_title(f'Natural vs RS Domain - {dataset_name}')
        ax2.set_xlabel('Layer Index')
        ax2.set_ylabel('Mean Attention Entropy')
        ax2.legend(fontsize=7)
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        fig_path = os.path.join(save_dir, f'Fig_S8_2b_AttentionEntropy_{dataset_name}.png')
        save_both(plt, fig_path, dpi=600)
        plt.close()
        tqdm.write(f"Saved: {fig_path}")  # 修改点3：用tqdm.write替代print
        # ===== Fig. S8.2c: global-head ratio stacked area (representative models) =====
        # Select representative models (DINOv3-Base, Large, RS, etc.)
        rep_keywords = ['dinov3-vit-base', 'dinov3-vit-large', 'selectivemae']
        fig, ax = plt.subplots(figsize=(10, 5))
        for model_key in df['model'].unique():
            if any(kw in model_key.lower() for kw in rep_keywords):
                md = df[df['model'] == model_key].sort_values('layer')
                ax.plot(md['layer'], md['GH_ratio_mean'], '-o', label=model_key)
                ax.fill_between(md['layer'],
                                md['GH_ratio_mean'] - md['GH_ratio_std'],
                                md['GH_ratio_mean'] + md['GH_ratio_std'],
                                alpha=0.2)
        ax.set_title(f'Global Head Ratio per Layer - {dataset_name}')
        ax.set_xlabel('Layer Index')
        ax.set_ylabel('Global Head Ratio')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig_path = os.path.join(save_dir, f'Fig_S8_2c_GlobalHeadRatio_{dataset_name}.png')
        save_both(plt, fig_path, dpi=600)
        plt.close()
        tqdm.write(f"Saved: {fig_path}")  # 修改点3：用tqdm.write替代print
        # ===== Table S8.2: last-layer attention metrics and Cohen's d =====
        # Get the last layer of each model
        last_layer_df = df.loc[df.groupby('model')['layer'].idxmax()]
        # Locate the baseline model (DINOv3-Base) row
        base_rows = last_layer_df[last_layer_df['model'].str.contains(baseline_model_keyword, case=False)]
        if not base_rows.empty:
            base_row = base_rows.iloc[0]
            base_ad_mean = base_row['AD_mean']
            base_ae_mean = base_row['AE_mean']
            base_gh_mean = base_row['GH_ratio_mean']
        else:
            base_ad_mean = base_ae_mean = base_gh_mean = None
        # Compute Cohen's d from aggregated mean and standard deviation
        def cohens_d(mean1, std1, mean2, std2):
            pooled_std = np.sqrt((std1 ** 2 + std2 ** 2) / 2)
            if pooled_std == 0:
                return 0.0
            return (mean1 - mean2) / pooled_std
        table_rows = []
        for _, row in last_layer_df.iterrows():
            model_key = row['model']
            if base_ad_mean is not None:
                d_ad = cohens_d(base_ad_mean, base_row['AD_std'],
                                row['AD_mean'], row['AD_std'])
                d_ae = cohens_d(base_ae_mean, base_row['AE_std'],
                                row['AE_mean'], row['AE_std'])
                d_gh = cohens_d(base_gh_mean, base_row['GH_ratio_std'],
                                row['GH_ratio_mean'], row['GH_ratio_std'])
            else:
                d_ad = d_ae = d_gh = None
            table_rows.append({
                'model': model_key,
                'AD_mean': row['AD_mean'],
                'AE_mean': row['AE_mean'],
                'GH_ratio_mean': row['GH_ratio_mean'],
                'Cohen_d_AD_vs_Baseline': d_ad,
                'Cohen_d_AE_vs_Baseline': d_ae,
                'Cohen_d_GH_vs_Baseline': d_gh,
            })
        table_df = pd.DataFrame(table_rows)
        table_path = os.path.join(save_dir, f'Table_S8_2_LastLayer_{dataset_name}.csv')
        table_df.to_csv(table_path, index=False)
        tqdm.write(f"Saved: {table_path}")  # 修改点3：用tqdm.write替代print
        # Optional: print summary
        tqdm.write(f"\n=== {dataset_name} Last Layer Summary ===")  # 修改点3：用tqdm.write替代print
        tqdm.write(table_df.to_string(index=False))  # 修改点3：用tqdm.write替代print
# ============================================================
# Entry point
# ============================================================
if __name__ == '__main__':
    # Update configuration
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULT_SAVE_DIR = os.path.join(config.RESULT_DIR, "results", "08_Step2_attention_pattern_analysis")
    os.makedirs(os.path.join(config.RESULT_DIR, "results", "08_Step2_attention_pattern_analysis"), exist_ok=True)
    dataset_names = config.CLS_IMAGE_NAMES
    # dataset_names = config.NATURAL_IMAGE_NAMES
    MODELS = config.VFM_MODELS
    all_metrics = {}
# Outer progress bar at position 0, leave=True
    for model_key, model_cfg in tqdm(MODELS.items(), desc="Extracting features", position=0, leave=True):
        attention_pattern = model_cfg["attention_pattern"]
        if attention_pattern == "none":
            continue
        model, extract_fn = init_model(model_key, model_cfg, device)
        patch_size = 16
        if "dinov3" in model_key.lower():
            patch_size = model.config.patch_size  # 返回整数 16
        for dataset_name in dataset_names:
            dataset_root = os.path.join(DATASET_DIR, dataset_name)
            tqdm.write(f"加载数据集: {dataset_name} from {dataset_root}")  # 修改点3：用tqdm.write替代print
            image_paths, labels, class_names = load_image_paths_and_labels(dataset_root)
            tqdm.write(f"共 {len(image_paths)} 张图像, {len(class_names)} 个类别")  # 修改点3：用tqdm.write替代print
            cache_f = os.path.join(config.vfm_attention_cache_dir_cls, f"{model_key}_{dataset_name}_attn.npz")
            os.makedirs(os.path.dirname(cache_f), exist_ok=True)
            if os.path.exists(cache_f):
                tqdm.write(f"加载缓存: {cache_f}")  # 修改点3：用tqdm.write替代print
                metrics = load_metrics_from_npz(cache_f)
            else:
                metrics = extract_attention_for_model(
                    extract_fn=extract_fn,
                    model_key=model_key,
                    attention_pattern=attention_pattern,
                    patch_size=patch_size,
                    image_size=IMAGE_SIZE,
                    image_paths=image_paths,
                    device=device,
                    batch_size=config.feature_batch_size  # 使用全局 batch_size
                )
                # Save to cache file
                save_metrics_to_npz(metrics, cache_f)
                tqdm.write(f"缓存已保存: {cache_f}")  # 修改点3：用tqdm.write替代print
            all_metrics[model_key + "_" + dataset_name] = metrics
            tqdm.write(f"  {model_key}  提取 {dataset_name} 特征 -> 已完成")  # 修改点3：用tqdm.write替代print
        del model
        torch.cuda.empty_cache()
    # Aggregate and plot
    aggregate_and_plot(
        model_metrics_dict=all_metrics, dataset_names=dataset_names, models=MODELS, save_dir=RESULT_SAVE_DIR)