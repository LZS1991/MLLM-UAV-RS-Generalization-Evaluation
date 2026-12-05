#!/usr/bin/env python3
"""
P0-1：外部效度验证，微调实验 + 冻结特征 vs 微调性能排名相关
===================================================================
核心问题: 冻结特征的内部指标能否预测真实微调性能?

实验设计:
1. 从32个模型中选取代表性子集 (10个，覆盖3种paradigm×3种domain)
2. 在2个场景分类数据集上做完整微调 (AID + NWPU-RESISC45)
3. 报告冻结特征指标 (R3, H_var, k-NN, NMI) 与微调Top-1准确率的:
   - Spearman ρ 排名相关 (主指标)
   - Kendall τ
   - Top-k hit rate (前k个冻结特征最好的模型在微调中是否也是最好的)
   - Selection regret (选了次优模型的机会成本)

微调协议:
- 冻结 backbone 最后2层之前的所有层 → 只微调最后2层 + 分类头
- 标准数据增强: RandomResizedCrop(224) + RandomHorizontalFlip
- AdamW, lr=1e-4, batch_size=64, 30 epochs, cosine schedule
- 5-fold cross-validation, 报告 mean±std

输入: 数据集目录 + 模型配置
输出: results/10_Step5_External_Validity/
      - finetune_results.json (微调准确率)
      - frozen_vs_finetune_correlation.json (排名相关分析)
      - frozen_vs_finetune_correlation.csv

需求: GPU, torch>=2.0, transformers, timm
运行时间: 约 10 models × 2 datasets × 5 folds × 30 epochs ≈ 3000 GPU-minutes

说明: 外部效度验证脚本
创建日期: 2026-08-05
"""

import os
import sys
import json
import hashlib
from datetime import datetime
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from copy import deepcopy
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import transforms, datasets
from sklearn.model_selection import StratifiedKFold
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_features
from utils.saver import save_json, save_csv
from utils.config import Config
from utils.math_tools import is_perfect_square_binary
from utils.freeze_backbone import (
    resolve_blocks, block_tail_budget_table, partial_freeze_tail, set_frozen_eval,
)

# 使用与特征提取脚本完全一致的模型加载方式
from libraries.RSP.rsp_model import init_rsp_model
from models.torch_model import (
    init_transformers_model, init_timm_model,
    init_satlas_sentinel2_model, init_mtp_vit_model, init_satmae_pp_model
)
from models.huggingface_model import init_huggingface_model
from utils.feature_extraction import (
    SelectiveMAEViT, dinov3_extract_features,
    selectiveMAE_extract_features, rsp_extract_features,
    transformers_extract_features, timm_extract_features,
    satlas_sentinel2_extract_features,
)

config = Config()

# ============================================================
# 模型子集选择 (10个，使用 Config.VFM_MODELS 中的 key)
# ============================================================
FINETUNE_MODEL_KEYS = [
    # Natural Scene
    "DINOv3-ViT-Base-lvd1689m",
    "facebook-vit-mae-base",
    "google-vit-base",
    # Remote Sensing Satellite
    "DINOv3-ViT-Large-sat493m",
    "SelectiveMAE-ViT-Base-13M",
    "RSP-VitAEv2-S",
    # # RS Anomalous
    "GFM_SwinB",
    "MTP_ViT_B_RVSA",
    # # Architecture diversity
    "facebook-convnext-base",
    "microsoft-swinv2-base",
]

FINETUNE_DATASETS = ["AID", "NWPU-RESISC45"]
N_FOLDS = 5

# 尾部解冻档位（block 级，K ∈ {1,2,3}）
FINETUNE_K_LIST = [1, 2, 3]


# ============================================================
# 数据增强 (与特征提取脚本一致)
# ============================================================

def get_train_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def get_val_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ============================================================
# 模型加载 (完全复用现有代码库，不下载新权重)
# ============================================================

# 各模型前向输出的特征维度 (用于构建分类头)。模块级常量, 供 init_model_for_finetune
# 与 fine_tune_fold 的续跑逻辑共同引用。
# 注意: RSP/GFM 的 Swin 实际用 embed_dim=96 构造, forward_features 输出 768 维,
# 不是标准 Swin-Base 的 1024。
FEATURE_DIMS = {
    # ViT-Base variants
    "DINOv3-ViT-Base-lvd1689m": 768,
    "SelectiveMAE-ViT-Base-4M": 768, "SelectiveMAE-ViT-Base-13M": 768,
    "facebook-vit-mae-base": 768, "microsoft-beit-base": 768,
    "google-vit-base": 768, "timm-deit3_base": 768, "timm-eva02-base": 768,
    "MTP_ViT_B_RVSA": 768,
    # ViT-Large variants
    "DINOv3-ViT-Large-lvd1689m": 1024, "DINOv3-ViT-Large-sat493m": 1024,
    "SelectiveMAE-ViT-Large-4M": 1024, "SelectiveMAE-ViT-Large-13M": 1024,
    "facebook-vit-mae-large": 1024, "microsoft-beit-large": 1024,
    "google-vit-large": 1024, "timm-deit3_large": 1024, "timm-eva02-large": 1024,
    "MTP_ViT_L_RVSA": 1024, "SatMAEPP_rgb": 1024,
    # Swin-Base
    "Sentinel2_SwinB_MI_RGB": 1024, "Sentinel2_SwinB_SI_RGB": 1024,
    "Aerial_SwinB_MI": 1024, "Aerial_SwinB_SI": 1024,
    "GFM_SwinB": 768, "microsoft-swinv2-base": 1024,
    # Swin-Large
    "microsoft-swinv2-large": 1536,
    # Swin-Tiny
    "RSP-Swin-T": 768,
    # ConvNeXt
    "facebook-convnext-base": 1024, "facebook-convnext-large": 1536,
    # Others (实测校正: VitAEv2-S 的 forward_features 输出 (B, 49, 512), 均值池化后为 512)
    "RSP-VitAEv2-S": 512, "RSP-RN-50": 2048,
}


def init_model_for_finetune(model_key: str, config: Config, device: str = "cuda"):
    """
    使用与 00_Step1_VFM_detection_extraction_features.py 完全一致的模型加载方式。
    返回: model (nn.Module), feature_dim (int)
    所有权重从本地 CUSTOM_CACHE_DIR / TORCH_WEIGHTS_PATH 加载，不会下载。
    """
    model_cfg = config.VFM_MODELS[model_key]
    model_name = model_cfg["model_name"]
    CACHE_DIR = config.CUSTOM_CACHE_DIR
    WEIGHTS_DIR = config.TORCH_WEIGHTS_PATH
    IMG_SIZE = config.IMAGE_SIZE

    dim = FEATURE_DIMS.get(model_key, 768)

    print(f"  Loading {model_key} (dim={dim})...", end=" ")

    if "dinov3" in model_key.lower():
        model = init_huggingface_model(CACHE_DIR, model_name, device)
        print("✓ (HuggingFace)")
    elif "selectivemae" in model_key.lower():
        model_type = model_name.split("/")[-1].replace(".pth", "")
        weight_path = os.path.join(WEIGHTS_DIR, model_name)
        # freeze=False：否则 SelectiveMAEViT 默认会把整个 backbone 的
        # requires_grad 置 False，后续 block 级解冻无法生效。
        model = SelectiveMAEViT(model_type=model_type, weight_path=weight_path,
                                image_size=IMG_SIZE, freeze=False).to(device)
        print("✓ (SelectiveMAE)")
    elif "rsp" in model_key.lower() or "gfm" in model_key.lower():
        model = init_rsp_model(WEIGHTS_DIR, model_name, IMG_SIZE, device)
        print("✓ (RSP/GFM)")
    elif "mtp_vit" in model_key.lower():
        model, _ = init_mtp_vit_model(WEIGHTS_DIR, model_name, device)
        model = model.to(device)
        print("✓ (MTP)")
    elif "satmaepp" in model_key.lower():
        model = init_satmae_pp_model(WEIGHTS_DIR, model_name, IMG_SIZE, IMG_SIZE // 16, device)
        print("✓ (SatMAEPP)")
    elif "sentinel2_swin" in model_key.lower() or "aerial_swin" in model_key.lower():
        model, _ = init_satlas_sentinel2_model(WEIGHTS_DIR, model_name, IMG_SIZE, device=device)
        print("✓ (Satlas Sentinel2/Aerial)")
    elif "timm-eva02" in model_key.lower() or "timm-deit3" in model_key.lower():
        model, _ = init_timm_model(CACHE_DIR, model_name, IMG_SIZE, device)
        print("✓ (timm)")
    elif "facebook-vit-mae" in model_key.lower():
# MAE 加载"纯编码器" ViTMAEModel，而非 ViTMAEForPreTraining。
        # ViTMAEForPreTraining 是预训练模型: (1) 前向会对输入 patch 做随机掩码,
# 被掩码 patch 替换为 mask_token 嵌入，微调时这些位置的特征非真实图像特征；
        # (2) 其返回 ViTMAEForPreTrainingOutput(预训练输出), 没有 last_hidden_state /
        # pooler_output, 直接用于分类微调会报 "Unexpected model output format" 错误。
        # 使用 ViTMAEModel(编码器, 不做掩码) 返回标准 BaseModelOutput(last_hidden_state /
        # hidden_states), 便于微调。权重从本地 CACHE_DIR 加载, 不会下载。
        from transformers import ViTMAEModel
        weight_path = os.path.join(CACHE_DIR, model_name)
        model = ViTMAEModel.from_pretrained(
            weight_path, output_hidden_states=True, output_attentions=True).to(device)
        print("✓ (MAE encoder)")
    elif any(kw in model_key.lower() for kw in ["google-vit", "facebook-convnext",
                                                "microsoft-beit",
                                                "microsoft-swinv2"]):
        model, _ = init_transformers_model(CACHE_DIR, model_name, IMG_SIZE, device)
        print("✓ (transformers)")
    else:
        raise ValueError(f"Unknown model loading strategy for: {model_key}")

    # ---- 可选: 探测真实特征维度, 防止 feature_dims 表声明维度与实际不符 ----
    # 用法: 运行前设置环境变量 PROBE_FEATURE_DIM=1, 启动后会打印每个模型的
    # 声明维度 vs 实际输出维度, 据此校正 feature_dims 表。
    if os.environ.get("PROBE_FEATURE_DIM", "0") == "1":
        try:
            model.eval()
            with torch.no_grad():
                dummy = torch.zeros(2, 3, IMG_SIZE, IMG_SIZE).to(device)
                real_dim = int(extract_image_features(model, dummy, model_key).shape[-1])
            status = "OK " if real_dim == dim else "MISMATCH"
            print(f"\n    [dim-probe] {model_key}: declared={dim}, actual={real_dim} {status}")
        except Exception as e:
            print(f"\n    [dim-probe] {model_key}: probe failed: {e}")

    model.eval()
    return model, dim


# ============================================================
# 特征提取: 从模型获取图像级特征向量 (复用现有提取逻辑)
# ============================================================

def extract_image_features(model, images: torch.Tensor, model_key: str) -> torch.Tensor:
    """
    从模型前向传播的输出中提取图像级特征向量 (B, D)。

实现要点:
    - 走 init_transformers_model 的模型 (vit-mae / convnext / swinv2 / beit / google-vit):
* vit-mae 加载"纯编码器" ViTMAEModel（见 models/torch_model.py），不再做
        随机掩码, 返回标准 BaseModelOutput(含 last_hidden_state / hidden_states),
避免 ViTMAEForPreTraining 返回 ViTMAEForPreTrainingOutput 无法取特征的问题；
      * convnext / swinv2 / beit / google-vit 返回任务特定的 Output 对象, 这里统一
        从 last_hidden_state / hidden_states[-1] 取最后一层特征, 再按模型结构 pooling。
    - SelectiveMAE 使用 forward_features 取最后一层特征图, 再 reshape 为 (B, N, C)。
    - RSP / GFM / MTP 等使用各自的 forward_features。
    """
    model_key_l = model_key.lower()

    with torch.set_grad_enabled(True):
        # ── HuggingFace transformers 系列 (vit-mae / convnext / swinv2 / beit / google-vit) ──
        if any(kw in model_key_l for kw in ["facebook-vit-mae", "microsoft-beit",
                                             "facebook-convnext", "microsoft-swinv2",
                                             "google-vit"]):
            # 这些模型在 init_transformers_model 中已开启 output_hidden_states=True
            outputs = model(images, output_hidden_states=True)
            # 统一取最后一层隐藏状态作为序列特征 (B, seq, C) 或 (B, C, H, W)。
            # 优先用 last_hidden_state(标准 BaseModelOutput), 回退到 hidden_states[-1]。
            if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
                last_hidden = outputs.last_hidden_state
            else:
                last_hidden = outputs.hidden_states[-1]

            if "convnext" in model_key_l:
                # (B, C, H, W) -> (B, H*W, C)
                last_hidden = last_hidden.permute(0, 2, 3, 1).reshape(
                    last_hidden.size(0), -1, last_hidden.size(1))
                # ConvNeXt 无 CLS token, 取空间均值
                return last_hidden.mean(dim=1)
            elif "vit-mae" in model_key_l:
                # MAE: 编码器首位是 CLS token(预训练时未参与重构, 表征较弱),
                # 参照特征提取脚本, 去掉 CLS 并对 patch token 做均值池化。
                # last_hidden 形状为 (B, 1+196, C) 或 (B, 1+3136, C)。
                return last_hidden[:, 1:, :].mean(dim=1)
            else:
                # beit / swinv2 / google-vit: 使用 CLS token
                return last_hidden[:, 0, :]

        # ── DINOv3 (HuggingFace ViTModel 基类) ──
        elif "dinov3" in model_key_l:
            outputs = model(pixel_values=images, output_hidden_states=True)
            return outputs.last_hidden_state[:, 0, :]

        # ── SelectiveMAE ──
        elif "selectivemae" in model_key_l:
            outputs = model.forward_features(images)  # tuple of (B, C, H, W)
            feat = outputs[-1]
            feat = feat.permute(0, 2, 3, 1).reshape(feat.size(0), -1, feat.size(1))
            # 无 CLS, 取 patch token 均值
            return feat.mean(dim=1)

        # ── RSP / GFM ──
        elif "rsp" in model_key_l or "gfm" in model_key_l:
            outputs = model.forward_features(images)
            if isinstance(outputs, torch.Tensor):
                if outputs.ndim == 4:
                    outputs = outputs.permute(0, 2, 3, 1).reshape(
                        outputs.size(0), -1, outputs.size(1))
                if outputs.ndim == 3:
                    # 若有 CLS (第0位) 且序列非完全平方, 取 CLS; 否则取均值
                    return outputs[:, 0, :] if not is_perfect_square_binary(outputs.shape[1]) else outputs.mean(dim=1)
                return outputs
            raise ValueError(f"Unexpected RSP output for {model_key}: {type(outputs)}")

        # ── MTP / SatMAE-PP ──
        elif "mtp_vit" in model_key_l:
            outputs = model.forward_features(images)
            if isinstance(outputs, (list, tuple)):
                outputs = outputs[-1]
            if outputs.ndim == 4:
                outputs = outputs.permute(0, 2, 3, 1).reshape(
                    outputs.size(0), -1, outputs.size(1))
            if outputs.ndim == 3:
                return outputs[:, 0, :] if not is_perfect_square_binary(outputs.shape[1]) else outputs.mean(dim=1)
            return outputs

        else:
            # 兜底: 通用 Output 对象 / Tensor / tuple
            outputs = model(images)
            if hasattr(outputs, "last_hidden_state"):
                return outputs.last_hidden_state[:, 0, :]
            if hasattr(outputs, "pooler_output"):
                return outputs.pooler_output
            if isinstance(outputs, torch.Tensor):
                if outputs.ndim == 2:
                    return outputs
                if outputs.ndim == 3:
                    return outputs[:, 0, :] if not is_perfect_square_binary(outputs.shape[1]) else outputs.mean(dim=1)
            if isinstance(outputs, tuple):
                feat = outputs[0]
                return feat[:, 0, :] if feat.ndim == 3 else feat
            raise ValueError(f"Unexpected model output format for {model_key}: {type(outputs)}")


def fine_tune_fold(
        model, model_key: str, feature_dim: int, n_classes: int,
        train_loader, val_loader, device: str,
        epochs: int = 30, lr: float = 1e-4,
        freeze_k: int = 2,
) -> Dict:
    """
    单 fold 微调。

    策略（依据 `部分微调协议方案-20260824.md`）:
    - 原子单位 = block（固定分辨率下的 attention+MLP / conv block）；
    - 下采样层（patch-merge / downsample / reduction cell）始终冻结；
    - 尾→头、整数结算：解冻尾部 freeze_k 个整 block；
    - 冻结部分切回 eval（关 dropout）。
新增分类头，使用与特征提取脚本一致的特征提取方式。
    """
    # ── 冻结/解冻：全骨干冻结，仅解冻尾部 freeze_k 个整 block ──
    freeze_info = partial_freeze_tail(model, model_key, freeze_k)
    set_frozen_eval(model)

    print(
        f"    [freeze] K={freeze_info['k']}/{freeze_info['n_blocks']} blocks, "
        f"unfrozen={freeze_info['unfrozen_params']:,}/{freeze_info['total_params']:,} "
        f"params = {freeze_info['unfrozen_fraction'] * 100:.2f}%"
    )

    head = nn.Sequential(
        nn.LayerNorm(feature_dim),
        nn.Linear(feature_dim, n_classes),
    ).to(device)

    # 优化器（仅优化可训练参数 + head）
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters())) + list(head.parameters())
    optimizer = optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    train_losses = []
    val_accs = []

    # 单一进度条：跨所有 epoch 的 batch 逐步推进，始终只占用一行
    total_batches = epochs * (len(train_loader) + len(val_loader))
    pbar = tqdm(
        total=total_batches,
        desc="  Training",
        unit="batch",
        leave=True,
        ncols=100,
    )
    for epoch in range(epochs):
        # Train：先进入训练态，再把冻结部分切回 eval（关 dropout）
        model.train()
        head.train()
        set_frozen_eval(model)
        epoch_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # 提取特征 (复用与特征提取脚本一致的逻辑)
            with torch.set_grad_enabled(True):
                features = extract_image_features(model, images, model_key)

                logits = head(features)
                loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            pbar.set_postfix(
                phase=f"train E{epoch + 1}/{epochs}",
                loss=f"{loss.item():.4f}",
            )
            pbar.update(1)

        train_loss = epoch_loss / len(train_loader)
        train_losses.append(train_loss)
        scheduler.step()

        # Validate
        model.eval()
        head.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                features = extract_image_features(model, images, model_key)
                logits = head(features)
                pred = logits.argmax(dim=1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)
                pbar.set_postfix(
                    phase=f"val E{epoch + 1}/{epochs}",
                    val_acc=f"{correct / total:.4f}",
                )
                pbar.update(1)

        val_acc = correct / total
        val_accs.append(val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        # 每个 epoch 完成后刷新进度条的右侧信息（仍在同一行）
        pbar.set_postfix(
            phase=f"E{epoch + 1}/{epochs}",
            train_loss=f"{train_loss:.4f}",
            val_acc=f"{val_acc:.4f}",
            best=f"{best_val_acc:.4f}",
        )

    pbar.close()

    return {
        "best_val_acc": best_val_acc,
        "final_val_acc": val_accs[-1],
        "train_losses": train_losses,
        "val_accs": val_accs,
        "freeze_k": freeze_info["k"],
        "n_blocks": freeze_info["n_blocks"],
        "unfrozen_params": freeze_info["unfrozen_params"],
        "total_params": freeze_info["total_params"],
        "unfrozen_fraction": freeze_info["unfrozen_fraction"],
    }


# ============================================================
# 断点续跑工具函数
# ============================================================

def empty_cuda_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe_save_json(obj, path):
    """
    原子写 JSON：
    1. 先写临时文件；
    2. flush + fsync；
    3. os.replace 原子替换目标文件。
    这样即使中途断电，也不容易损坏已有 JSON。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")

    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())

    os.replace(tmp_path, path)


def is_completed(result: Optional[Dict]) -> bool:
    """
    判断某个 model/dataset 任务是否已经完成。
    兼容旧格式：
    - 有 status == completed；
    - 或者有 mean_acc 且 fold_accs >= N_FOLDS。
    """
    if not isinstance(result, dict):
        return False

    if result.get("status") == "completed" and "mean_acc" in result:
        return True

    return "mean_acc" in result and len(result.get("fold_accs", [])) >= N_FOLDS


def get_completed_k_map(result: Optional[Dict]) -> Dict[int, set]:
    """
    从 fold_details 解析"已完成的 (fold, K)"集合。

    返回 {fold_idx: set(completed_k)}。
    只统计 budget_details 里确实带 best_val_acc 的 K（视为有效完成）。
    """
    completed = {}
    if not isinstance(result, dict):
        return completed

    for fd in result.get("fold_details", []):
        if not isinstance(fd, dict):
            continue
        fold_idx = fd.get("fold")
        if fold_idx is None:
            continue

        ks = set()
        for bd in fd.get("budget_details", []):
            if isinstance(bd, dict) and bd.get("freeze_k") is not None \
                    and bd.get("best_val_acc") is not None:
                ks.add(int(bd["freeze_k"]))
        completed[int(fold_idx)] = ks

    return completed


def is_fully_completed(result: Optional[Dict], k_list: List[int]) -> bool:
    """
    判断某个 model/dataset 在当前 FINETUNE_K_LIST 下是否"完全完成"：
    所有 fold（0..N_FOLDS-1）× 所有 K 都有已完成记录。

    兼容旧格式：若结果没有 budget_details（旧版单档结果），
    则退回用 is_completed 判断。
    """
    if not isinstance(result, dict):
        return False

    completed = get_completed_k_map(result)
    if not completed:
        # 无 budget_details（旧格式），退回旧判断
        return is_completed(result)

    target_ks = set(k_list)
    for fold_idx in range(N_FOLDS):
        if not target_ks.issubset(completed.get(fold_idx, set())):
            return False
    return True


def normalize_finetune_result(label: str, result: Dict) -> Optional[Dict]:
    """
    规范化已有结果，使其适合断点续跑。

    作用：
    1. 补全 model / dataset 字段；
    2. 清洗 fold_accs；
    3. 如果旧结果因为 bug 保存了超过 5 个 fold，截断到前 5 个；
    4. 根据当前 fold_accs 重新计算 mean/std/ci；
    5. 未完成任务不保留 mean_acc，防止 Phase 2 误用部分结果。
    """
    if not isinstance(result, dict):
        return None

    result = deepcopy(result)

    if "/" in label:
        m, d = label.split("/", 1)
        result.setdefault("model", m)
        result.setdefault("dataset", d)

    # fold_details 落盘格式：list，元素含 fold / budget_details。
    # 保留所有 fold 记录（含部分完成 K 的 fold），不再按 fold_accs 截断，
    # 否则会丢失"某个 fold 只完成部分 K"的续跑状态。
    details = result.get("fold_details", [])
    if not isinstance(details, list):
        details = []

    # 从 fold_details 重建 fold_accs（代表值 = 完整完成全部 K 的 fold 的 K=2 档）。
    # 这是防御性重建：确保 fold_accs 与 fold_details 始终一致。
    fold_accs = []
    for fd in details:
        if not isinstance(fd, dict):
            continue
        budget = fd.get("budget_details", [])
        if not isinstance(budget, list):
            budget = []
        ks = {bd.get("freeze_k") for bd in budget if isinstance(bd, dict)}
        if set(FINETUNE_K_LIST).issubset(ks) and fd.get("best_val_acc") is not None:
            fold_accs.append(float(fd["best_val_acc"]))

    if len(fold_accs) > N_FOLDS:
        fold_accs = fold_accs[:N_FOLDS]

    result["fold_accs"] = fold_accs
    result["fold_details"] = details
    result["n_splits"] = N_FOLDS
    result["completed_folds"] = len(fold_accs)

    if len(fold_accs) == N_FOLDS:
        result["status"] = "completed"
        result["mean_acc"] = float(np.mean(fold_accs))
        result["std_acc"] = float(np.std(fold_accs))
        result["ci_95"] = float(1.96 * np.std(fold_accs) / np.sqrt(len(fold_accs)))
        result.pop("error", None)
    else:
        if result.get("status") == "completed":
            result["status"] = "partial"
        elif result.get("status") not in ("partial", "error", "pending", "running"):
            result["status"] = "partial" if fold_accs else "pending"

        # 未完成任务不应该有最终统计量
        result.pop("mean_acc", None)
        result.pop("std_acc", None)
        result.pop("ci_95", None)

    result["updated_at"] = result.get("updated_at", datetime.now().isoformat())
    return result


def run_full_finetune(model_key: str, dataset_name: str,
                      config, device: str = "cuda",
                      existing_result: Optional[Dict] = None,
                      save_callback=None,
                      batch_size: int = 32,
                      epochs: int = 30) -> Dict:
    """
    对单个 (model, dataset) 对运行 5-fold 微调。

    支持断点续跑：
    - existing_result: 之前保存的该 label 的结果，可包含已完成 fold_accs；
    - save_callback: 每完成一个 fold 调用一次，用于原子落盘；
    - 如果中途中断，下次运行会从已完成 fold 的下一折继续。
    """
    now = lambda: datetime.now().isoformat()

    result = {
        "model": model_key,
        "dataset": dataset_name,
        "n_splits": N_FOLDS,
        "status": "pending",
        "fold_accs": [],
        "fold_details": [],
        "updated_at": now(),
    }

    # 合并旧结果
    if isinstance(existing_result, dict):
        if existing_result.get("model", model_key) == model_key and \
                existing_result.get("dataset", dataset_name) == dataset_name:
            for k in [
                "n_classes", "n_samples", "feature_dim", "fold_accs", "fold_details",
                "status", "error", "updated_at", "dataset_fingerprint"
            ]:
                if k in existing_result:
                    result[k] = existing_result[k]
        else:
            print("  ⚠ Existing result model/dataset mismatch; ignoring old partial result")

    # 清洗已有 fold_accs（每个 fold 一个代表值，K=2 档）
    fold_accs = []
    raw_accs = result.get("fold_accs", [])
    if isinstance(raw_accs, list):
        for x in raw_accs:
            try:
                fold_accs.append(float(x))
            except Exception:
                pass

    if len(fold_accs) > N_FOLDS:
        fold_accs = fold_accs[:N_FOLDS]

    # fold_details 落盘格式：list，元素含 fold / budget_details 字段。
    # 内存中以 dict[fold_idx] 维护，便于按 (fold, K) 粒度续跑。
    details = result.get("fold_details", [])
    if not isinstance(details, list):
        details = []
    details_by_fold = {}
    for fd in details:
        if isinstance(fd, dict) and fd.get("fold") is not None:
            details_by_fold[int(fd["fold"])] = fd

    result.update({
        "fold_accs": fold_accs,
        "fold_details": details,
        "completed_folds": len(fold_accs),
        "n_splits": N_FOLDS,
    })

    # 如果当前 K 档位下所有 fold × K 都已完成，直接返回（跳过）
    if is_fully_completed(result, FINETUNE_K_LIST):
        result.update({
            "status": "completed",
            "mean_acc": float(np.mean(fold_accs)) if fold_accs else None,
            "std_acc": float(np.std(fold_accs)) if fold_accs else None,
            "ci_95": float(1.96 * np.std(fold_accs) / np.sqrt(len(fold_accs))) if fold_accs else None,
            "updated_at": now(),
        })
        result.pop("error", None)

        if save_callback is not None:
            save_callback(result)

        return result

    dataset_path = os.path.join(config.DATASET_DIR, dataset_name)
    if not os.path.exists(dataset_path):
        msg = f"Dataset not found: {dataset_path}"
        print(f"  ⚠ {msg}")
        result.update({
            "status": "error",
            "error": msg,
            "updated_at": now(),
        })
        if save_callback is not None:
            save_callback(result)
        return result

    full_dataset = datasets.ImageFolder(dataset_path, transform=get_val_transforms())
    labels = np.array([s[1] for s in full_dataset.samples])
    n_classes = len(full_dataset.classes)

    if len(labels) == 0:
        msg = f"Dataset empty: {dataset_path}"
        print(f"  ⚠ {msg}")
        result.update({
            "status": "error",
            "error": msg,
            "updated_at": now(),
        })
        if save_callback is not None:
            save_callback(result)
        return result

    # 用 label 序列生成数据集指纹，避免数据集变化后仍然错误续跑
    label_digest = hashlib.md5(np.asarray(labels, dtype=np.int64).tobytes()).hexdigest()

    old_n_classes = result.get("n_classes", None)
    old_n_samples = result.get("n_samples", None)
    old_fp = result.get("dataset_fingerprint", None)

    result["n_classes"] = n_classes
    result["n_samples"] = len(full_dataset)
    result["dataset_fingerprint"] = label_digest
    result["batch_size"] = batch_size
    result["epochs"] = epochs

    print(f"  Dataset: {dataset_name}, {len(full_dataset)} images, {n_classes} classes")

    # 如果数据集发生变化，则不能继续复用旧 fold 结果
    if len(fold_accs) > 0:
        if (old_n_classes is not None and old_n_classes != n_classes) or \
                (old_n_samples is not None and old_n_samples != len(full_dataset)) or \
                (old_fp is not None and old_fp != label_digest):
            print("  ⚠ Dataset changed since previous partial result; restarting this label")
            fold_accs, details = [], []
            details_by_fold = {}
            result.update({
                "fold_accs": fold_accs,
                "fold_details": details,
                "completed_folds": 0,
                "status": "pending",
            })

    # feature_dim：优先使用旧结果中的值，避免额外加载一次模型。
    # 但若旧值与当前 feature_dims 表声明不一致（例如曾因硬编码错误写入了脏值），
# 重新探测真实维度，避免脏 feature_dim 覆盖代码中的修正值。
    feature_dim = result.get("feature_dim", None)
    declared_dim = FEATURE_DIMS.get(model_key, None)
    need_resolve = feature_dim is None or (
        declared_dim is not None and int(feature_dim) != declared_dim
    )
    if need_resolve:
        try:
            model_ref, feature_dim = init_model_for_finetune(model_key, config, device)
            del model_ref
            empty_cuda_cache()
            result["feature_dim"] = feature_dim
        except Exception as e:
            msg = f"Model loading failed: {e}"
            print(f"  ⚠ Failed to load {model_key}: {e}")
            result.update({
                "status": "error",
                "error": msg,
                "updated_at": now(),
            })
            if save_callback is not None:
                save_callback(result)
            return result
    else:
        feature_dim = int(feature_dim)

    completed_folds = len(fold_accs)
    if completed_folds > 0:
        print(f"  Resume from fold {completed_folds + 1}/{N_FOLDS}; completed folds: {fold_accs}")

    result.update({
        "status": "partial" if completed_folds > 0 else "running",
        "completed_folds": completed_folds,
        "updated_at": now(),
    })

    if save_callback is not None:
        save_callback(result)

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    # 将 details_by_fold 同步回 result["fold_details"]（list 格式，按 fold 排序）
    def _sync_details():
        ordered = [details_by_fold[i] for i in sorted(details_by_fold.keys())]
        result["fold_details"] = ordered
        # 同步 fold_accs：从已"完整完成全部 K"的 fold 里取代表值（K=2）
        nonlocal fold_accs
        accs = []
        for i in sorted(details_by_fold.keys()):
            fd = details_by_fold[i]
            if set(FINETUNE_K_LIST).issubset({d["freeze_k"] for d in fd.get("budget_details", [])}):
                if fd.get("best_val_acc") is not None:
                    accs.append(float(fd["best_val_acc"]))
        fold_accs = accs
        result["fold_accs"] = fold_accs
        result["completed_folds"] = len(fold_accs)

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        # 该 fold 已完成的 K 集合
        fd = details_by_fold.get(fold_idx, {"fold": fold_idx, "budget_details": []})
        done_ks = {d["freeze_k"] for d in fd.get("budget_details", [])}
        pending_ks = [k for k in FINETUNE_K_LIST if k not in done_ks]

        if not pending_ks:
            # 该 fold 全部 K 已完成，跳过
            continue

        tqdm.write(f"    Fold {fold_idx + 1}/{N_FOLDS}: "
                   f"pending K = {pending_ks}, done K = {sorted(done_ks)}")

        # 为训练集应用数据增强
        train_dataset_aug = deepcopy(full_dataset)
        train_dataset_aug.transform = get_train_transforms()
        train_subset_aug = Subset(train_dataset_aug, train_idx)
        val_subset = Subset(full_dataset, val_idx)

        train_loader = DataLoader(
            train_subset_aug,
            batch_size=batch_size,
            shuffle=True,
            num_workers=1
        )
        val_loader = DataLoader(
            val_subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=1
        )

        model_copy = None
        try:
            for freeze_k in pending_ks:
                tqdm.write(f"      K={freeze_k} block(s) unfrozen ...")
                model_copy, _ = init_model_for_finetune(model_key, config, device)
                k_result = fine_tune_fold(
                    model_copy, model_key, feature_dim, n_classes,
                    train_loader, val_loader, device,
                    epochs=epochs, freeze_k=freeze_k,
                )
                k_entry = {
                    "freeze_k": k_result["freeze_k"],
                    "n_blocks": k_result["n_blocks"],
                    "unfrozen_params": k_result["unfrozen_params"],
                    "total_params": k_result["total_params"],
                    "unfrozen_fraction": k_result["unfrozen_fraction"],
                    "best_val_acc": float(k_result["best_val_acc"]),
                    "final_val_acc": float(k_result["final_val_acc"]),
                }
                # 立即并入该 fold 的 budget_details，并落盘（中断后可恢复）
                fd["budget_details"].append(k_entry)
                # 若该 K 是代表档（K=2），更新 fold 级代表值
                if freeze_k == 2 or (2 not in FINETUNE_K_LIST and freeze_k == FINETUNE_K_LIST[0]):
                    fd["representative_k"] = freeze_k
                    fd["best_val_acc"] = k_entry["best_val_acc"]
                    fd["final_val_acc"] = k_entry["final_val_acc"]
                details_by_fold[fold_idx] = fd
                _sync_details()

                if save_callback is not None:
                    save_callback(result)

                del model_copy
                model_copy = None
                empty_cuda_cache()

            tqdm.write(f"    Fold {fold_idx + 1}/{N_FOLDS} all K done")

        except Exception as e:
            if model_copy is not None:
                del model_copy
            empty_cuda_cache()

            msg = f"Fold {fold_idx + 1} failed: {e}"
            print(f"error: {e}")
            result.update({
                "status": "error",
                "error": msg,
                "updated_at": now(),
            })

            if save_callback is not None:
                save_callback(result)

            return result

        _sync_details()
        result.update({
            "status": "partial" if len(fold_accs) < N_FOLDS else "completed",
            "updated_at": now(),
        })

        if len(fold_accs) == N_FOLDS:
            result.update({
                "mean_acc": float(np.mean(fold_accs)),
                "std_acc": float(np.std(fold_accs)),
                "ci_95": float(1.96 * np.std(fold_accs) / np.sqrt(len(fold_accs))),
            })
            result.pop("error", None)

        if save_callback is not None:
            save_callback(result)

    _sync_details()
    if len(fold_accs) == N_FOLDS and result.get("status") != "completed":
        result.update({
            "status": "completed",
            "mean_acc": float(np.mean(fold_accs)),
            "std_acc": float(np.std(fold_accs)),
            "ci_95": float(1.96 * np.std(fold_accs) / np.sqrt(len(fold_accs))),
            "updated_at": now(),
        })

        if save_callback is not None:
            save_callback(result)

    return result


# ============================================================
# 排名相关分析
# ============================================================

def load_frozen_metrics(config, models: List[str], datasets: List[str]) -> Dict[str, Dict]:
    """
    从已有 per-dataset CSV 加载冻结特征指标。

    使用 feature_space_metrics_summary_per_dataset.csv。
    """
    csv_path = os.path.join(
        config.RESULT_DIR, "results", "09_Step0_general_data_preparation",
        "feature_space_metrics_summary_per_dataset.csv"
    )
    if not os.path.exists(csv_path):
        print(f"  ⚠ Frozen metrics CSV not found: {csv_path}")
        return {}

    df = pd.read_csv(csv_path)
    metrics = {}

    for model_key in models:
        model_df = df[df["model"] == model_key]
        if len(model_df) == 0:
            continue
        model_metrics = {}
        for ds in datasets:
            ds_df = model_df[model_df["dataset"] == ds]
            if len(ds_df) > 0:
                model_metrics[ds] = {
                    "R3": float(ds_df["R3"].values[0]),
                    "r1": float(ds_df["r1"].values[0]),
                    "H_var": float(ds_df["H_var"].values[0]),
                }
        if model_metrics:
            metrics[model_key] = model_metrics

    return metrics


def compute_ranking_correlation(
        finetune_results: Dict[str, Dict],
        frozen_metrics: Dict[str, Dict],
        frozen_metric_name: str = "R3",
):
    """
    计算冻结特征指标与微调性能之间的排名相关性。

处理要点:
    - finetune_results 的 key 可能是 model/dataset；
    - 真正用于匹配 frozen_metrics 的 model 名应来自 ft_data["model"]。
    """
    rows = []

    for key, ft_data in finetune_results.items():
        if "mean_acc" not in ft_data:
            continue

        if "/" in key:
            default_model, default_ds = key.split("/", 1)
        else:
            default_model, default_ds = key, None

        model_name = ft_data.get("model", default_model)
        ds = ft_data.get("dataset", default_ds)

        if model_name is None or ds is None:
            continue

        ft_acc = ft_data["mean_acc"]
        frozen_val = frozen_metrics.get(model_name, {}).get(ds, {}).get(frozen_metric_name, None)

        if frozen_val is not None:
            rows.append({
                "pair": f"{model_name}/{ds}",
                "model": model_name,
                "dataset": ds,
                "paradigm": config.VFM_MODELS.get(model_name, {}).get("paradigm", "Unknown"),
                "domain": config.VFM_MODELS.get(model_name, {}).get("domain", "Unknown"),
                "finetune_accuracy": ft_acc,
                f"frozen_{frozen_metric_name}": frozen_val,
            })

    if len(rows) < 5:
        return {"error": "Insufficient data points (< 5)"}

    df = pd.DataFrame(rows)

    # Per-dataset Spearman
    per_dataset = {}
    for ds in df["dataset"].unique():
        ds_df = df[df["dataset"] == ds]
        if len(ds_df) >= 5:
            rho, p = stats.spearmanr(ds_df["finetune_accuracy"], ds_df[f"frozen_{frozen_metric_name}"])
            tau, p_tau = stats.kendalltau(ds_df["finetune_accuracy"], ds_df[f"frozen_{frozen_metric_name}"])

            per_dataset[ds] = {
                "spearman_rho": float(rho),
                "spearman_p": float(p),
                "kendall_tau": float(tau),
                "kendall_p": float(p_tau),
                "n_models": len(ds_df),
            }

    # Pooled (cross-dataset)
    rho_pooled, p_pooled = stats.spearmanr(df["finetune_accuracy"], df[f"frozen_{frozen_metric_name}"])
    tau_pooled, p_tau_pooled = stats.kendalltau(df["finetune_accuracy"], df[f"frozen_{frozen_metric_name}"])

    # Top-k hit rate
    k = max(1, len(df) // 3)  # top 1/3

    top_frozen = df.nlargest(k, f"frozen_{frozen_metric_name}")
    top_finetune = df.nlargest(k, "finetune_accuracy")

    # 使用 model/dataset pair 判断 hit rate，比只比较 model 更严格
    hit_rate = len(set(top_frozen["pair"]) & set(top_finetune["pair"])) / k

    # Selection regret:
    # 如果按冻结指标选了 top-1，它的微调准确率与真正最好的差多少
    best_frozen_model = df.loc[df[f"frozen_{frozen_metric_name}"].idxmax()]
    best_finetune_acc = df["finetune_accuracy"].max()
    selection_regret = best_finetune_acc - best_frozen_model["finetune_accuracy"]

    return {
        "frozen_metric": frozen_metric_name,
        "n_total": len(df),
        "pooled": {
            "spearman_rho": float(rho_pooled),
            "spearman_p": float(p_pooled),
            "kendall_tau": float(tau_pooled),
            "kendall_p": float(p_tau_pooled),
        },
        "per_dataset": per_dataset,
        "top_k_hit_rate": float(hit_rate),
        "k": k,
        "selection_regret": float(selection_regret),
        "selection_regret_pct": float(selection_regret / best_finetune_acc * 100),
    }


def main():
    parser = argparse.ArgumentParser(description="External Validity: Fine-tuning Correlation")
    parser.add_argument("--skip_finetune", action="store_true",
                        help="Skip fine-tuning, only compute correlation from saved results")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                        help="Override model subset (use keys from Config.VFM_MODELS)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-run selected model/dataset pairs even if completed results exist")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Training batch size; reduce this if CUDA OOM occurs")
    parser.add_argument("--epochs", type=int, default=30,
                        help="Fine-tuning epochs per fold")
    args = parser.parse_args()

    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Step5_External_Validity"
    )
    os.makedirs(output_dir, exist_ok=True)

    device = args.device if torch.cuda.is_available() else "cpu"

    print(f"\n{'='*60}")
    print("P0-1: External Validity — Fine-tuning Correlation")
    print(f"Device: {device}")
    print(f"{'='*60}")


    # 选择模型子集
    if args.models:
        model_keys = args.models
    else:
        model_keys = FINETUNE_MODEL_KEYS

    finetune_results = {}
    finetune_json_path = os.path.join(output_dir, "finetune_results_new.json")

    # ============================================================
    # 启动时加载已有结果，实现断点续跑
    # ============================================================
    if os.path.exists(finetune_json_path):
        try:
            with open(finetune_json_path, "r", encoding="utf-8") as f:
                raw_results = json.load(f)

            for label, res in raw_results.items():
                norm = normalize_finetune_result(label, res)
                if norm is not None:
                    finetune_results[label] = norm

            n_completed = sum(1 for v in finetune_results.values() if is_completed(v))
            n_pending = len(finetune_results) - n_completed

            print(f"  Loaded {len(finetune_results)} existing results "
                  f"({n_completed} completed, {n_pending} pending/partial/error)")

        except Exception as e:
            print(f"  ⚠ Failed to load existing results from {finetune_json_path}: {e}")
            print("  ⚠ Starting with empty result dict; old file may be corrupted.")
            finetune_results = {}

    # 如果指定 --force，则删除本次选择的 model/dataset 结果，强制重跑
    if args.force:
        removed = 0
        for model_key in model_keys:
            for ds_name in FINETUNE_DATASETS:
                label = f"{model_key}/{ds_name}"
                if label in finetune_results:
                    finetune_results.pop(label)
                    removed += 1

        if removed > 0:
            print(f"  --force: removed {removed} selected existing results")
            safe_save_json(finetune_results, finetune_json_path)

    # ============================================================
    # Phase 1: 微调
    # ============================================================
    if not args.skip_finetune:
        print(f"\n{'='*60}")
        print(f"Phase 1: Fine-tuning {len(model_keys)} models × {len(FINETUNE_DATASETS)} datasets")
        print(f"Each: {N_FOLDS}-fold CV × {args.epochs} epochs")
        print(f"{'='*60}")

        for model_key in model_keys:
            # 获取 paradigm/domain 用于显示
            model_cfg = config.VFM_MODELS.get(model_key, {})
            paradigm = model_cfg.get("paradigm", "Unknown")
            domain = model_cfg.get("domain", "Unknown")

            for ds_name in FINETUNE_DATASETS:
                label = f"{model_key}/{ds_name}"
                existing = finetune_results.get(label, None)

                # 当前 K 档位下所有 fold × K 都完成则跳过
                if is_fully_completed(existing, FINETUNE_K_LIST):
                    print(f"\n--- {label} --- already completed, skip. Use --force to rerun.")
                    continue

                if existing and existing.get("status") == "error":
                    print(f"\n--- {label} ({paradigm}, {domain}) --- "
                          f"previous error: {existing.get('error', 'unknown')}; retrying")
                elif existing and get_completed_k_map(existing):
                    done_counts = get_completed_k_map(existing)
                    done_str = ", ".join(
                        f"fold{f}:K{sorted(ks)}" for f, ks in sorted(done_counts.items())
                    )
                    print(f"\n--- {label} ({paradigm}, {domain}) --- "
                          f"resuming; completed (fold:K) = {done_str}")
                else:
                    print(f"\n--- {label} ({paradigm}, {domain}) ---")

                # 每个 fold 完成后都会调用这个 callback，将结果原子写入磁盘
                def _save(res, label=label):
                    norm = normalize_finetune_result(label, res)
                    if norm is not None:
                        finetune_results[label] = norm
                    safe_save_json(finetune_results, finetune_json_path)

                try:
                    result = run_full_finetune(
                        model_key, ds_name, config, device,
                        existing_result=existing,
                        save_callback=_save,
                        batch_size=args.batch_size,
                        epochs=args.epochs,
                    )

                    if result is not None:
                        _save(result)

                except KeyboardInterrupt:
                    print("\nInterrupted by user. Saving current progress...")
                    safe_save_json(finetune_results, finetune_json_path)
                    raise

                except Exception as e:
                    print(f"  ⚠ Unexpected error for {label}: {e}")

                    old = finetune_results.get(label, existing or {})
                    if not isinstance(old, dict):
                        old = {}

                    old.update({
                        "model": model_key,
                        "dataset": ds_name,
                        "status": "error",
                        "error": str(e),
                        "updated_at": datetime.now().isoformat(),
                    })

                    norm = normalize_finetune_result(label, old)
                    finetune_results[label] = norm if norm is not None else old

                    safe_save_json(finetune_results, finetune_json_path)
                    empty_cuda_cache()

                    # 单个任务失败不退出整个流程，继续下一个任务
                    continue

        # Phase 1 结束后再保存一次最终状态
        safe_save_json(finetune_results, finetune_json_path)

    else:
        if finetune_results:
            print(f"  Loaded {len(finetune_results)} saved fine-tuning results")
        else:
            print(f"  ⚠ No saved results at {finetune_json_path}")
            print("  ⚠ No fine-tuning results. Exiting.")
            return

    # ============================================================
    # Phase 2: 排名相关分析
    # ============================================================
    print(f"\n{'='*60}")
    print("Phase 2: Ranking Correlation Analysis")
    print(f"{'='*60}")

    # 加载冻结特征指标
    frozen_metrics = load_frozen_metrics(config, model_keys, FINETUNE_DATASETS)
    print(f"  Loaded frozen metrics for {len(frozen_metrics)} models")

    # 只使用已经完成的微调结果
    ft_flat = {}
    for label, result in finetune_results.items():
        norm = normalize_finetune_result(label, result)
        if norm is None or not is_completed(norm):
            continue

        if norm.get("model") not in model_keys or norm.get("dataset") not in FINETUNE_DATASETS:
            continue

        ft_flat[label] = norm

    if len(ft_flat) == 0:
        print("  ⚠ No completed fine-tuning results available for correlation.")
        return

    # 对每个冻结指标计算排名相关
    all_correlations = {}
    for metric_name in ["R3", "r1", "H_var"]:
        print(f"\nMetric: {metric_name}")
        corr = compute_ranking_correlation(ft_flat, frozen_metrics, metric_name)

        if "error" not in corr:
            print(f"    Pooled Spearman ρ = {corr['pooled']['spearman_rho']:.4f} "
                  f"(p={corr['pooled']['spearman_p']:.4f})")
            print(f"    Pooled Kendall τ   = {corr['pooled']['kendall_tau']:.4f} "
                  f"(p={corr['pooled']['kendall_p']:.4f})")
            print(f"    Top-{corr['k']} hit rate = {corr['top_k_hit_rate']:.2%}")
            print(f"    Selection regret  = {corr['selection_regret']:.4f} "
                  f"({corr['selection_regret_pct']:.1f}%)")
        else:
            print(f"    {corr['error']}")

        all_correlations[metric_name] = corr

    # ============================================================
    # 保存结果
    # ============================================================
    safe_save_json(
        all_correlations,
        os.path.join(output_dir, "frozen_vs_finetune_correlation_new.json")
    )

    # 生成汇总 CSV
    summary_rows = []
    for metric_name, corr in all_correlations.items():
        if "error" in corr:
            summary_rows.append({
                "frozen_metric": metric_name,
                "n_models_x_datasets": 0,
                "spearman_rho": None,
                "spearman_p": None,
                "kendall_tau": None,
                "kendall_p": None,
                "top_k_hit_rate": None,
                "selection_regret": None,
                "selection_regret_pct": None,
                "error": corr["error"],
            })
            continue

        summary_rows.append({
            "frozen_metric": metric_name,
            "n_models_x_datasets": corr["n_total"],
            "spearman_rho": corr["pooled"]["spearman_rho"],
            "spearman_p": corr["pooled"]["spearman_p"],
            "kendall_tau": corr["pooled"]["kendall_tau"],
            "kendall_p": corr["pooled"]["kendall_p"],
            "top_k_hit_rate": corr["top_k_hit_rate"],
            "selection_regret": corr["selection_regret"],
            "selection_regret_pct": corr["selection_regret_pct"],
            "error": None,
        })

    save_csv(
        pd.DataFrame(summary_rows),
        os.path.join(output_dir, "correlation_summary_new.csv")
    )

    # ============================================================
    # 透明报告表：每个 (model, dataset, fold, K) 的实际解冻参数量/比例 + Top-1
    # ============================================================
    unfreeze_rows = []
    for label, result in finetune_results.items():
        norm = normalize_finetune_result(label, result)
        if norm is None:
            continue
        if norm.get("model") not in model_keys or norm.get("dataset") not in FINETUNE_DATASETS:
            continue
        for fd in norm.get("fold_details", []):
            for bd in fd.get("budget_details", []):
                unfreeze_rows.append({
                    "model": norm.get("model"),
                    "dataset": norm.get("dataset"),
                    "fold": fd.get("fold"),
                    "freeze_k": bd.get("freeze_k"),
                    "n_blocks": bd.get("n_blocks"),
                    "unfrozen_params": bd.get("unfrozen_params"),
                    "total_params": bd.get("total_params"),
                    "unfrozen_fraction": bd.get("unfrozen_fraction"),
                    "best_val_acc": bd.get("best_val_acc"),
                })

    if unfreeze_rows:
        save_csv(
            pd.DataFrame(unfreeze_rows),
            os.path.join(output_dir, "unfreeze_report_new.csv")
        )
        print(f"   Unfreeze report: {os.path.join(output_dir, 'unfreeze_report_new.csv')}")

    print(f"\n{'='*60}")
    print(f"✅ Results saved to: {output_dir}")
    print(f"   Key files: finetune_results_new.json, correlation_summary_new.csv, unfreeze_report_new.csv")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
