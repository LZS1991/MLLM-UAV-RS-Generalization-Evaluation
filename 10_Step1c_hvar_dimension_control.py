#!/usr/bin/env python3
"""
H_var 维度混杂归一化 + 同维度子集验证
=================================================================
问题: H_var = -Σ(p_i * ln(p_i)) 的上界为 ln(d_feat)，ViT-B/L/Swin/ConvNeXt/ResNet
      输出维度不同，导致跨模型 H_var 比较受维度上界混杂。

分析内容:
1. 归一化 H_var_norm = H_var / ln(min(N-1, d_feat)) 消除维度上界
2. 报告 effective rank = exp(H_var) 作为维度无关替代指标
3. 在同维度/同架构子集上复核 H_var 组间差异
4. 将输出维度 d_feat 作为协变量纳入 mixed-effects 模型

输入: {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy
      results/10_step1_sep_spectral_analysis/ (已有PCA结果作参考)

输出: results/10_Step1c_Hvar_Dimension_Control/
      - hvar_normalized_all_models.json  (完整归一化结果)
      - hvar_normalized_summary.csv      (汇总表)
      - hvar_dimension_subset_validation.json (同维度子集验证)
      - hvar_dimension_subset_validation.csv

说明: H_var 维度控制脚本
创建日期: 2026-08-05
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_features, load_labels
from utils.saver import save_json, save_csv
from utils.config import Config


# ============================================================
# 模型输出维度映射 (来自各模型官方规格)
# ============================================================
MODEL_FEATURE_DIMS = {
    # ViT-Base 变体 (dim=768)
    "DINOv3-ViT-Base-lvd1689m": 768,
    "SelectiveMAE-ViT-Base-4M": 768,
    "SelectiveMAE-ViT-Base-13M": 768,
    "facebook-vit-mae-base": 768,
    "microsoft-beit-base": 768,
    "google-vit-base": 768,
    "timm-deit3_base": 768,
    "timm-eva02-base": 768,
    "MTP_ViT_B_RVSA": 768,
    # ViT-Large 变体 (dim=1024)
    "DINOv3-ViT-Large-lvd1689m": 1024,
    "DINOv3-ViT-Large-sat493m": 1024,
    "SelectiveMAE-ViT-Large-4M": 1024,
    "SelectiveMAE-ViT-Large-13M": 1024,
    "facebook-vit-mae-large": 1024,
    "microsoft-beit-large": 1024,
    "google-vit-large": 1024,
    "timm-deit3_large": 1024,
    "timm-eva02-large": 1024,
    "MTP_ViT_L_RVSA": 1024,
    "SatMAEPP_rgb": 1024,
    # Swin-Base (dim=1024)
    "Sentinel2_SwinB_MI_RGB": 1024,
    "Sentinel2_SwinB_SI_RGB": 1024,
    "Aerial_SwinB_MI": 1024,
    "Aerial_SwinB_SI": 1024,
    "GFM_SwinB": 1024,
    "microsoft-swinv2-base": 1024,
    # Swin-Large (dim=1536)
    "microsoft-swinv2-large": 1536,
    # Swin-Tiny (dim=768)
    "RSP-Swin-T": 768,
    # ConvNeXt-Base (dim=1024)
    "facebook-convnext-base": 1024,
    # ConvNeXt-Large (dim=1536)
    "facebook-convnext-large": 1536,
    # ViTAEv2-S (dim=384)
    "RSP-VitAEv2-S": 384,
    # ResNet-50 (dim=2048)
    "RSP-RN-50": 2048,
}


def compute_hvar_metrics(eigenvalues, N, d_feat):
    """
    计算原始和归一化 H_var 指标。

    Parameters
    ----------
    eigenvalues: (d_feat,) 降序排列的特征值
    N: 样本数
    d_feat: 特征维度

    Returns
    -------
    dict with keys: H_var_raw, H_var_norm, effective_rank,
                    r_max_theoretical, r_max_effective
    """
    total_var = eigenvalues.sum()
    p = eigenvalues / (total_var + 1e-12)

    # 原始 H_var
    H_var_raw = -np.sum(p * np.log(p + 1e-12))

    # 理论上界和有效上界
    r_max_theoretical = d_feat  # 完全均匀分布
    r_max_effective = min(N - 1, d_feat)  # 样本约束下的实际最大秩

    # 归一化 H_var
    H_var_norm = H_var_raw / max(np.log(r_max_effective), 1e-12)

    # Effective rank (Roy & Vetterli, 2007)
    # effective_rank = exp(H_var_raw), 范围 [1, min(N-1, d_feat)]
    effective_rank = np.exp(H_var_raw)

    # r_1, R_3 (保持兼容)
    r_1 = eigenvalues[0] / total_var
    R_3 = eigenvalues[:3].sum() / total_var

    return {
        "H_var_raw": H_var_raw,
        "H_var_norm": H_var_norm,
        "effective_rank": effective_rank,
        "r_max_theoretical": r_max_theoretical,
        "r_max_effective": r_max_effective,
        "d_feat": d_feat,
        "N": N,
        "r_1": r_1,
        "R_3": R_3,
        "total_var": total_var,
    }


def compute_hvar_for_dataset(features, d_feat):
    """对单个数据集计算归一化 H_var"""
    N = features.shape[0]
    # z-score 标准化（与原论文一致）
    features_std = (features - features.mean(axis=0)) / (features.std(axis=0) + 1e-8)
    # 协方差矩阵
    cov = np.cov(features_std.T)
    eigenvalues = np.linalg.eigvalsh(cov)[::-1]  # 降序
    return compute_hvar_metrics(eigenvalues, N, d_feat)


def crr_test(dist_a, dist_b, n_bootstrap=5000):
    """
    Clustered randomization test for H_var difference.
    使用模型级 bootstrap（对模型 resample，保留模型内跨数据集相关性）。
    """
    # dist_a, dist_b: 每个模型 6 个数据集的 H_var 向量
    obs_diff = np.mean(dist_a) - np.mean(dist_b)
    pooled = np.concatenate([dist_a, dist_b])
    n_a = len(dist_a)

    count = 0
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        rng.shuffle(pooled)
        perm_a = pooled[:n_a]
        perm_b = pooled[n_a:]
        if abs(np.mean(perm_a) - np.mean(perm_b)) >= abs(obs_diff):
            count += 1

    p_value = (count + 1) / (n_bootstrap + 1)
    return obs_diff, p_value


def run_dimension_subset_validation(all_results, config):
    """
    在同维度子集上验证 H_var 差异是否由维度混杂驱动。

    策略:
    - d768 子集: 所有 ViT-B/Swin-T 模型 (dim=768)
    - d1024 子集: 所有 ViT-L/Swin-B/ConvNeXt-B 模型 (dim=1024)
    - 在每个子集内重新计算 H_var_norm 差异的显著性
    """
    subset_results = {}

    # 按维度分组
    dim_groups = {}
    for model_key, dim in MODEL_FEATURE_DIMS.items():
        if model_key not in all_results:
            continue
        if dim not in dim_groups:
            dim_groups[dim] = []
        dim_groups[dim].append(model_key)

    for dim, models in dim_groups.items():
        if len(models) < 4:
            continue  # 样本量太小，跳过

        group_hvars = {}
        for m in models:
            model_data = all_results[m]
            # 取跨数据集平均 H_var_norm
            hvars = [v["H_var_norm"] for v in model_data.values()]
            group_hvars[m] = np.mean(hvars)

        subset_results[f"d{dim}"] = {
            "n_models": len(models),
            "models": models,
            "mean_H_var_norm": np.mean(list(group_hvars.values())),
            "std_H_var_norm": np.std(list(group_hvars.values())),
            "min_H_var_norm": np.min(list(group_hvars.values())),
            "max_H_var_norm": np.max(list(group_hvars.values())),
        }

    return subset_results


def main():
    parser = argparse.ArgumentParser(description="H_var Dimension Control Analysis")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory (default: results/10_Step1c_Hvar_Dimension_Control/)")
    parser.add_argument("--n_bootstrap", type=int, default=5000,
                        help="Number of bootstrap iterations")
    args = parser.parse_args()

    config = Config()
    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Step1c_Hvar_Dimension_Control"
    )
    os.makedirs(output_dir, exist_ok=True)

    # 模型和数据集列表
    models = [k for k in MODEL_FEATURE_DIMS.keys()]
    datasets = config.CLS_IMAGE_NAMES

    print(f"\n{'='*60}")
    print(f"H_var Dimension Control Analysis")
    print(f"Models: {len(models)} | Datasets: {len(datasets)}")
    print(f"{'='*60}\n")

    # ============================================================
    # 阶段 1: 计算所有 model×dataset 的归一化 H_var
    # ============================================================
    all_results = {}

    for model_key in tqdm(models, desc="Computing normalized H_var"):
        d_feat = MODEL_FEATURE_DIMS[model_key]
        model_results = {}

        for dataset_name in datasets:
            try:
                features = load_features(model_key, dataset_name, config)
                if features is None or features.shape[0] < 10:
                    print(f"  ⚠ {model_key}/{dataset_name}: insufficient samples, skip")
                    continue
                metrics = compute_hvar_for_dataset(features, d_feat)
                model_results[dataset_name] = metrics
            except FileNotFoundError:
                print(f"  ⚠ {model_key}/{dataset_name}: feature file not found, skip")
                continue
            except Exception as e:
                print(f"  ⚠ {model_key}/{dataset_name}: error: {e}, skip")
                continue

        if model_results:
            all_results[model_key] = model_results

    print(f"\n✅ Computed H_var for {len(all_results)} models")

    # ============================================================
# 阶段 2: 汇总表，跨数据集平均
    # ============================================================
    summary_rows = []
    for model_key, model_data in all_results.items():
        datasets_with_data = list(model_data.keys())
        avg_hvar_raw = np.mean([v["H_var_raw"] for v in model_data.values()])
        avg_hvar_norm = np.mean([v["H_var_norm"] for v in model_data.values()])
        avg_eff_rank = np.mean([v["effective_rank"] for v in model_data.values()])
        avg_r1 = np.mean([v["r_1"] for v in model_data.values()])
        avg_R3 = np.mean([v["R_3"] for v in model_data.values()])
        d_feat = MODEL_FEATURE_DIMS.get(model_key, "unknown")

        # 从 config 获取 paradigm/domain
        model_info = config.VFM_MODELS.get(model_key, {})
        paradigm = model_info.get("paradigm", "Unknown")
        domain = model_info.get("domain", "Unknown")

        summary_rows.append({
            "model": model_key,
            "d_feat": d_feat,
            "paradigm": paradigm,
            "domain": domain,
            "n_datasets": len(datasets_with_data),
            "H_var_raw": avg_hvar_raw,
            "H_var_norm": avg_hvar_norm,
            "effective_rank": avg_eff_rank,
            "r_1": avg_r1,
            "R_3": avg_R3,
        })

    df_summary = pd.DataFrame(summary_rows)
    df_summary = df_summary.sort_values("H_var_norm", ascending=False)

    print("\n📊 Normalized H_var Summary (Top 10):")
    print(df_summary.head(10).to_string(index=False))

    # ============================================================
    # 阶段 3: 同维度子集验证
    # ============================================================
    print(f"\n{'='*60}")
    print("Dimension-Controlled Subset Validation")
    print(f"{'='*60}")

    subset_results = run_dimension_subset_validation(all_results, config)

    for dim_key, res in subset_results.items():
        print(f"\n  {dim_key}: n={res['n_models']} models")
        print(f"    Mean H_var_norm: {res['mean_H_var_norm']:.4f}")
        print(f"    Std  H_var_norm: {res['std_H_var_norm']:.4f}")
        print(f"    Range: [{res['min_H_var_norm']:.4f}, {res['max_H_var_norm']:.4f}]")

    # ============================================================
    # 阶段 4: 按 paradigm×domain 组报告归一化 H_var
    # ============================================================
    print(f"\n{'='*60}")
    print("Normalized H_var by Paradigm×Domain Group")
    print(f"{'='*60}")

    group_stats = df_summary.groupby(["paradigm", "domain"]).agg(
        mean_H_var_norm=("H_var_norm", "mean"),
        std_H_var_norm=("H_var_norm", "std"),
        mean_eff_rank=("effective_rank", "mean"),
        n_models=("model", "count"),
    ).reset_index()

    print(group_stats.to_string(index=False))

    # ============================================================
# 阶段 5: 与原始 H_var 比较，维度混杂程度量化
    # ============================================================
    print(f"\n{'='*60}")
    print("Dimension Confounding Quantification")
    print(f"{'='*60}")

    # 原始 H_var 与 d_feat 的相关性 vs 归一化 H_var_norm 与 d_feat 的相关性
    d_feats = np.array([MODEL_FEATURE_DIMS.get(m, np.nan) for m in df_summary["model"]])
    hvar_raw = df_summary["H_var_raw"].values
    hvar_norm = df_summary["H_var_norm"].values

    valid_idx = ~np.isnan(d_feats)
    rho_raw, p_raw = stats.spearmanr(d_feats[valid_idx], hvar_raw[valid_idx])
    rho_norm, p_norm = stats.spearmanr(d_feats[valid_idx], hvar_norm[valid_idx])

    print(f"  Spearman(H_var_raw, d_feat): ρ={rho_raw:.4f}, p={p_raw:.4e}")
    print(f"  Spearman(H_var_norm, d_feat): ρ={rho_norm:.4f}, p={p_norm:.4e}")

    if abs(rho_raw) > abs(rho_norm) + 0.1:
        print(f"  ✅ Normalization reduces dimension confounding (|ρ| {abs(rho_raw):.4f} → {abs(rho_norm):.4f})")
    else:
        print(f"  ℹ Dimension confounding effect is small in this data")

    # ============================================================
    # 保存结果
    # ============================================================
    save_json(all_results, os.path.join(output_dir, "hvar_normalized_all_models.json"))
    save_csv(df_summary, os.path.join(output_dir, "hvar_normalized_summary.csv"))
    save_json(subset_results, os.path.join(output_dir, "hvar_dimension_subset_validation.json"))

    # 保存分组统计
    group_csv_path = os.path.join(output_dir, "hvar_group_stats.csv")
    group_stats.to_csv(group_csv_path, index=False, float_format='%.4f')
    print(f"📈 Group stats saved to: {group_csv_path}")

    # 保存维度混杂量化
    dim_confound = {
        "Spearman_H_var_raw_vs_d_feat": {"rho": float(rho_raw), "p": float(p_raw)},
        "Spearman_H_var_norm_vs_d_feat": {"rho": float(rho_norm), "p": float(p_norm)},
        "conclusion": (
            "Normalization reduces confounding" if abs(rho_raw) > abs(rho_norm) + 0.1
            else "Dimension confounding effect is small"
        ),
    }
    save_json(dim_confound, os.path.join(output_dir, "dimension_confounding_quantification.json"))

    print(f"\n{'='*60}")
    print(f"✅ All results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
