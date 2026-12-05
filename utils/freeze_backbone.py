"""
Partial Fine-Tuning 冻结/解冻协议实现（block 级 + 固定 K ∈ {1,2,3}）。

协议依据：`部分微调协议方案-20260824.md`
- 原子单位 = block（固定分辨率下的 attention+MLP / conv block）
- 下采样层（patch-merge / downsample / reduction cell）始终冻结
- 尾→头、整数结算：每个 block 要么整块解冻、要么整块冻结
- 固定解冻尾部 K 个 block（K ∈ {1,2,3}），并记录实际解冻参数量/比例
"""

import torch
import torch.nn as nn
from typing import List, Dict, Tuple


def resolve_blocks(model: nn.Module, model_key: str) -> Tuple[List[nn.Module], int, int]:
    """
    返回 (blocks, total_backbone_params, n_blocks)。

    blocks: 前向拓扑顺序的 block 列表（每个 block 是"固定分辨率下的
            attention+MLP / conv block"这一原子单元）。
    total_backbone_params: 骨干总参数量（含 embed / 下采样层 / 末层 norm）。
    """
    key = model_key.lower()

    # ---- HuggingFace ViT 系：DINOv3 / ViT-MAE / Google-ViT ----
    # transformers v5 的 DINOv3ViTModel 中 transformer 块直接挂在 self.layer
    # （nn.ModuleList），而非标准 ViT 的 model.encoder.layer。
    if "dinov3" in key:
        blocks = list(model.layer)
    elif any(k in key for k in ["vit-mae", "google-vit"]):
        blocks = list(model.encoder.layer)
    # ---- SelectiveMAE（wrapper 包裹 timm ViT）----
    elif "selectivemae" in key:
        blocks = list(model.selective_mae_vit.blocks)
    # ---- RSP-VitAEv2（ViTAE：stage 内含 RC 下采样 + NC block）----
    elif "rsp-vitaev2" in key:
        blocks = []
        for stage in model.layers:
            blocks.extend(list(stage.NC))          # NC = NormalCell block
            # stage.RC = ReductionCell（下采样），排除，保持冻结
    # ---- GFM SwinB（RSP SwinTransformer：stage 内含 blocks + downsample）----
    elif "gfm" in key and "swin" in key:
        blocks = []
        for stage in model.layers:
            blocks.extend(list(stage.blocks))
            # stage.downsample = PatchMerging，排除，保持冻结
    # ---- MTP ViT（RVSA_MTP，直接是 blocks）----
    elif "mtp" in key:
        blocks = list(model.blocks)
    # ---- HuggingFace ConvNeXt / ConvNeXtV2 ----
    elif "convnext" in key:
        blocks = []
        # ConvNeXtV2 的 backbone 属性名是 convnextv2（带 v2 后缀），
        # ConvNeXt 的是 convnext。两者内部都有 encoder.stages。
        backbone = model.convnextv2 if hasattr(model, "convnextv2") else model.convnext
        for stage in backbone.encoder.stages:
            blocks.extend(list(stage.layers))
            # stage.downsampling_layer，排除，保持冻结
    # ---- HuggingFace SwinV2 ----
    elif "swinv2" in key:
        blocks = []
        for stage in model.swinv2.encoder.layers:
            blocks.extend(list(stage.blocks))
            # stage.downsample，排除，保持冻结
    else:
        raise ValueError(
            f"Unsupported model for partial fine-tuning block resolution: {model_key}"
        )

    total = sum(p.numel() for p in model.parameters())
    return blocks, total, len(blocks)


def block_tail_budget_table(model, model_key, verbose=True) -> List[Dict]:
    """计算 K ∈ {1..n_blocks} 的尾部解冻参数量及占比，返回预算表。"""
    blocks, total, n = resolve_blocks(model, model_key)

    acc = 0
    table = []
    for k in range(1, n + 1):
        acc += sum(p.numel() for p in blocks[-k].parameters())
        frac = acc / total if total > 0 else 0.0
        table.append({"k": k, "unfrozen_params": acc, "fraction": frac})

    if verbose:
        print(f"[{model_key}] total backbone params = {total:,}, n_blocks = {n}")
        for row in table:
            print(f"  K={row['k']:2d} | {row['unfrozen_params']:>12,} params "
                  f"| {row['fraction'] * 100:6.2f}%")
    return table


def partial_freeze_tail(model, model_key, k: int) -> Dict:
    """
    全骨干冻结，仅解冻尾部 k 个整 block；下采样层因未被列入 blocks 而自然冻结。
    返回统计 {n_blocks, k, unfrozen_params, total_params, unfrozen_fraction}。
    """
    blocks, total, n = resolve_blocks(model, model_key)

    # 1) 全冻结（含 embed / 下采样层 / 末层 norm）
    model.requires_grad_(False)

    # 2) 只解冻尾部 k 个整 block
    k = max(0, min(k, n))
    unfrozen_params = 0
    for blk in blocks[-k:]:
        blk.requires_grad_(True)
        unfrozen_params += sum(p.numel() for p in blk.parameters())

    frac = unfrozen_params / total if total > 0 else 0.0
    return {
        "n_blocks": n,
        "k": k,
        "unfrozen_params": unfrozen_params,
        "total_params": total,
        "unfrozen_fraction": frac,
    }


def set_frozen_eval(model: nn.Module):
    """
    冻结部分切回 eval 态（关闭 dropout），避免冻结层向可训练尾部注入随机扰动。
    规则：若某模块不含任何可训练参数，则切回 eval。
    """
    for m in model.modules():
        if not any(p.requires_grad for p in m.parameters()):
            m.eval()
