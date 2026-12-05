#!/usr/bin/env python3
"""
聚类排列检验 + 完整 Spearman 矩阵
=================================================================
P1-2：以 model-level paired statistic 替代 Wilcoxon per-dataset,
      cluster permutation 或 hierarchical bootstrap
P1-3: 完整的 5×5 Spearman 矩阵，含精确 p 值和 BH-FDR 校正

输入: 已有的 PCA/Fréchet/下游结果 CSV
输出: results/10_Step4c_Cluster_Permutation/
      - cluster_permutation_results.json
      - cluster_permutation_summary.csv
      - spearman_complete_matrix.csv
      - spearman_family_block_bootstrap.json

说明: 聚类排列检验脚本
创建日期: 2026-08-05
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from typing import Dict, List, Tuple
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.saver import save_json, save_csv
from utils.config import Config


# 复用 MODEL_FAMILY_MAP (从 mixed_effects 脚本)
MODEL_FAMILY_MAP = {
    "DINOv3-ViT-Base-lvd1689m": "DINOv3", "DINOv3-ViT-Large-lvd1689m": "DINOv3",
    "DINOv3-ViT-Large-sat493m": "DINOv3",
    "facebook-vit-mae-base": "MAE", "facebook-vit-mae-large": "MAE",
    "microsoft-beit-base": "BEiT", "microsoft-beit-large": "BEiT",
    "google-vit-base": "ViT", "google-vit-large": "ViT",
    "timm-deit3_base": "DeiT3", "timm-deit3_large": "DeiT3",
    "timm-eva02-base": "EVA02", "timm-eva02-large": "EVA02",
    "facebook-convnext-base": "ConvNeXt", "facebook-convnext-large": "ConvNeXt",
    "microsoft-swinv2-base": "SwinV2", "microsoft-swinv2-large": "SwinV2",
    "Sentinel2_SwinB_MI_RGB": "Sentinel2", "Sentinel2_SwinB_SI_RGB": "Sentinel2",
    "Aerial_SwinB_MI": "Aerial", "Aerial_SwinB_SI": "Aerial",
    "SelectiveMAE-ViT-Base-4M": "SelectiveMAE", "SelectiveMAE-ViT-Base-13M": "SelectiveMAE",
    "SelectiveMAE-ViT-Large-4M": "SelectiveMAE", "SelectiveMAE-ViT-Large-13M": "SelectiveMAE",
    "RSP-RN-50": "RSP", "RSP-Swin-T": "RSP", "RSP-VitAEv2-S": "RSP",
    "MTP_ViT_B_RVSA": "MTP", "MTP_ViT_L_RVSA": "MTP",
    "GFM_SwinB": "GFM", "SatMAEPP_rgb": "SatMAEPP",
}


def model_block_bootstrap(model_values: Dict[str, np.ndarray],
                           n_iter: int = 5000) -> Dict[str, Dict]:
    """
    Model-block bootstrap: 对模型 resample，保留模型内跨数据集相关性。

    Parameters
    ----------
    model_values: {model_key: np.array of per-dataset metric values}
    n_iter: bootstrap 迭代次数

    Returns
    -------
    {model_key: {mean, ci_lower, ci_upper, se}}
    """
    model_keys = list(model_values.keys())
    n_models = len(model_keys)

    # 合并所有模型的值
    all_values = np.array([model_values[k] for k in model_keys])

    results = {}
    rng = np.random.RandomState(42)

    for i, key in enumerate(model_keys):
        boot_means = []
        for _ in range(n_iter):
            # Model-block resample
            indices = rng.choice(n_models, n_models, replace=True)
            boot_sample = all_values[indices]
            boot_means.append(boot_sample.mean(axis=0).mean())  # grand mean

        boot_means = np.array(boot_means)
        results[key] = {
            "mean": float(all_values[i].mean()),
            "se": float(boot_means.std()),
            "ci_95_lower": float(np.percentile(boot_means, 2.5)),
            "ci_95_upper": float(np.percentile(boot_means, 97.5)),
        }

    return results


def family_block_bootstrap(model_values: Dict[str, np.ndarray],
                            n_iter: int = 5000) -> Dict[str, Dict]:
    """
    Family-block bootstrap: 对 model family resample，而非单个模型。

    更保守：只在 family 层面进行置换，控制 family 内的相关结构。
    """
    model_keys = list(model_values.keys())
    families = [MODEL_FAMILY_MAP.get(k, k) for k in model_keys]
    unique_families = list(set(families))

    # 按 family 组织
    family_values = {}
    for f in unique_families:
        family_models = [k for k, fam in zip(model_keys, families) if fam == f]
        family_values[f] = np.array([
            model_values[k].mean() for k in family_models
        ])

    # Family-level bootstrap
    results = {}
    rng = np.random.RandomState(42)

    for i, key in enumerate(model_keys):
        fam = families[i]
        boot_means = []
        for _ in range(n_iter):
            boot_families = rng.choice(unique_families, len(unique_families), replace=True)
            boot_sample = []
            for f in boot_families:
                if f in family_values and len(family_values[f]) > 0:
                    boot_sample.append(rng.choice(family_values[f]))
            if boot_sample:
                boot_means.append(np.mean(boot_sample))

        boot_means = np.array(boot_means)
        results[key] = {
            "mean": float(np.array([model_values[k].mean() for k in model_keys if MODEL_FAMILY_MAP.get(k, k) == fam]).mean()),
            "se": float(boot_means.std()) if len(boot_means) > 0 else np.nan,
            "ci_95_lower": float(np.percentile(boot_means, 2.5)) if len(boot_means) > 0 else np.nan,
            "ci_95_upper": float(np.percentile(boot_means, 97.5)) if len(boot_means) > 0 else np.nan,
            "family": fam,
        }

    return results


def cluster_permutation_test(group_a_values: Dict[str, np.ndarray],
                              group_b_values: Dict[str, np.ndarray],
                              n_perm: int = 10000,
                              cluster_level: str = "model") -> Dict:
    """
    聚类置换检验 (clustered permutation test)。

    在 model 或 family 层级进行置换，控制聚类相关性。

    Parameters
    ----------
    group_a_values, group_b_values: {model_key: per-dataset values}
    n_perm: 置换次数
    cluster_level: "model" 或 "family"
    """
    # 合并
    all_models = list(group_a_values.keys()) + list(group_b_values.keys())
    all_values = []
    group_labels = []

    for k in group_a_values:
        all_values.append(group_a_values[k].mean())
        group_labels.append(0)
    for k in group_b_values:
        all_values.append(group_b_values[k].mean())
        group_labels.append(1)

    all_values = np.array(all_values)
    group_labels = np.array(group_labels)
    n_a = len(group_a_values)

    # 观测差异
    obs_diff = all_values[group_labels == 0].mean() - all_values[group_labels == 1].mean()
    obs_effect = obs_diff / all_values.std()  # Cohen's d (rough)

    # 聚类置换
    if cluster_level == "family":
        families = [MODEL_FAMILY_MAP.get(m, m) for m in all_models]
        unique_families = list(set(families))
        family_values = {
            f: all_values[np.array([i for i, m in enumerate(all_models) if families[i] == f])]
            for f in unique_families
        }

    rng = np.random.RandomState(42)
    perm_diffs = []

    for _ in range(n_perm):
        if cluster_level == "family":
            # Family-level permutation
            perm_families = rng.permutation(unique_families)
            perm_a = []
            perm_b = []
            midpoint = len(unique_families) // 2
            for j, f in enumerate(perm_families):
                vals = family_values[f]
                if j < midpoint:
                    perm_a.extend(vals.tolist())
                else:
                    perm_b.extend(vals.tolist())
            if perm_a and perm_b:
                perm_diffs.append(np.mean(perm_a) - np.mean(perm_b))
        else:
            # Model-level permutation
            perm_idx = rng.permutation(len(all_values))
            perm_a = all_values[perm_idx[:n_a]]
            perm_b = all_values[perm_idx[n_a:]]
            perm_diffs.append(perm_a.mean() - perm_b.mean())

    perm_diffs = np.array(perm_diffs)

    # 双侧 p 值
    p_two_sided = (np.sum(np.abs(perm_diffs) >= np.abs(obs_diff)) + 1) / (n_perm + 1)
    p_left = (np.sum(perm_diffs <= obs_diff) + 1) / (n_perm + 1)
    p_right = (np.sum(perm_diffs >= obs_diff) + 1) / (n_perm + 1)

    return {
        "obs_diff": float(obs_diff),
        "obs_cohens_d": float(obs_effect),
        "p_two_sided": float(p_two_sided),
        "p_left": float(p_left),
        "p_right": float(p_right),
        "n_perm": n_perm,
        "cluster_level": cluster_level,
        "n_models_a": len(group_a_values),
        "n_models_b": len(group_b_values),
        "perm_mean": float(perm_diffs.mean()),
        "perm_std": float(perm_diffs.std()),
    }


def run_pairwise_cluster_permutation(all_metric_data: Dict[str, Dict[str, np.ndarray]],
                                      group_pairs: List[Tuple[str, str]],
                                      metric_name: str,
                                      cluster_level: str = "family"):
    """
    对指定 group pairs 运行聚类置换检验。
    """
    results = {}
    for g_a, g_b in group_pairs:
        if g_a not in all_metric_data or g_b not in all_metric_data:
            continue
        label = f"{g_a}_vs_{g_b}"
        results[label] = cluster_permutation_test(
            all_metric_data[g_a], all_metric_data[g_b],
            cluster_level=cluster_level
        )
    return results


def compute_complete_spearman_matrix(df: pd.DataFrame,
                                      metric_cols: List[str],
                                      n_bootstrap: int = 5000) -> Dict:
    """
    计算完整的 Spearman 相关矩阵（含精确 p 值、BH-FDR q 值、bootstrap CI）。

    Parameters
    ----------
    df: 每行一个模型，columns 包含 metric_cols
    metric_cols: 指标列名列表
    n_bootstrap: bootstrap 迭代次数

    Returns
    -------
    dict with: rho_matrix, p_matrix, q_matrix (BH-FDR), ci_matrix
    """
    n_metrics = len(metric_cols)
    n_models = len(df)

    rho_matrix = np.zeros((n_metrics, n_metrics))
    p_matrix = np.zeros((n_metrics, n_metrics))
    ci_lower = np.zeros((n_metrics, n_metrics))
    ci_upper = np.zeros((n_metrics, n_metrics))

    # 提取数据
    data = df[metric_cols].values

    for i in range(n_metrics):
        for j in range(i, n_metrics):
            if i == j:
                rho_matrix[i, j] = 1.0
                p_matrix[i, j] = 0.0
                ci_lower[i, j] = 1.0
                ci_upper[i, j] = 1.0
                continue

            x = data[:, i]
            y = data[:, j]
            valid = ~(np.isnan(x) | np.isnan(y))
            if valid.sum() < 5:
                continue

            rho, p = stats.spearmanr(x[valid], y[valid])
            rho_matrix[i, j] = rho_matrix[j, i] = rho
            p_matrix[i, j] = p_matrix[j, i] = p

            # Bootstrap CI
            rng = np.random.RandomState(42)
            boot_rhos = []
            for _ in range(min(n_bootstrap, 1000)):  # 限制 bootstrap 数量
                idx = rng.choice(valid.sum(), valid.sum(), replace=True)
                rho_b, _ = stats.spearmanr(x[valid][idx], y[valid][idx])
                boot_rhos.append(rho_b)
            boot_rhos = np.array(boot_rhos)
            ci_lower[i, j] = ci_lower[j, i] = float(np.percentile(boot_rhos, 2.5))
            ci_upper[i, j] = ci_upper[j, i] = float(np.percentile(boot_rhos, 97.5))

    # BH-FDR 校正 (仅对非对角线元素)
    p_off_diag = []
    tri_indices = []
    for i in range(n_metrics):
        for j in range(i + 1, n_metrics):
            p_off_diag.append(p_matrix[i, j])
            tri_indices.append((i, j))

    p_off_diag = np.array(p_off_diag)
    q_off_diag = _bh_fdr(p_off_diag)

    q_matrix = np.ones((n_metrics, n_metrics))
    for (i, j), q in zip(tri_indices, q_off_diag):
        q_matrix[i, j] = q_matrix[j, i] = q

    # 转换为可序列化格式
    rho_dict = {}
    p_dict = {}
    q_dict = {}
    ci_dict = {}
    for i in range(n_metrics):
        for j in range(n_metrics):
            key = f"{metric_cols[i]}_vs_{metric_cols[j]}"
            rho_dict[key] = {
                "rho": float(rho_matrix[i, j]),
                "p": float(p_matrix[i, j]),
                "q_bh_fdr": float(q_matrix[i, j]),
                "ci_95": [float(ci_lower[i, j]), float(ci_upper[i, j])],
            }

    return {
        "n_models": n_models,
        "metrics": metric_cols,
        "generated_by": "10_Step4c_cluster_permutation.py",
        "method": ("Spearman rank correlation over the per-model cross-dataset means; two-sided p from "
                   "scipy.stats.spearmanr; q_bh_fdr by Benjamini-Hochberg over the off-diagonal pairs; "
                   "ci_95 by percentile bootstrap (min(n_bootstrap, 1000) resamples, RandomState(42))"),
        "source_csv_note": ("per-model cross-dataset means; must be regenerated after any upstream H_var / metric recomputation (v2, 2026-09-17)"),
        "rho_matrix": rho_matrix.tolist(),
        "p_matrix": p_matrix.tolist(),
        "q_matrix_bh_fdr": q_matrix.tolist(),
        "ci_lower": ci_lower.tolist(),
        "ci_upper": ci_upper.tolist(),
        "pairwise": rho_dict,
    }


def _bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction"""
    n = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    q_values = np.minimum(1, sorted_p * n / (np.arange(n) + 1))
    # 单调性约束
    for i in range(n - 2, -1, -1):
        q_values[i] = min(q_values[i], q_values[i + 1])
    result = np.zeros(n)
    result[order] = q_values
    return result


def compute_cohens_d_with_family_ci(group_a_values, group_b_values,
                                      n_bootstrap=5000):
    """
    计算 Cohen's d 效应量，使用 family-block bootstrap CI。

    与原论文的区别:
    - 原论文: model-level bootstrap (可能低估 SE)
- family-level bootstrap（更保守）
    """
    a_mean = np.mean([v.mean() for v in group_a_values.values()])
    b_mean = np.mean([v.mean() for v in group_b_values.values()])

    all_a = np.concatenate([v for v in group_a_values.values()])
    all_b = np.concatenate([v for v in group_b_values.values()])
    pooled_std = np.sqrt((np.var(all_a) + np.var(all_b)) / 2)

    d = (a_mean - b_mean) / max(pooled_std, 1e-8)

    # Family-block bootstrap
    a_families = [MODEL_FAMILY_MAP.get(k, k) for k in group_a_values.keys()]
    b_families = [MODEL_FAMILY_MAP.get(k, k) for k in group_b_values.keys()]
    unique_a_fams = list(set(a_families))
    unique_b_fams = list(set(b_families))

    rng = np.random.RandomState(42)
    boot_ds = []
    for _ in range(n_bootstrap):
        boot_a_fams = rng.choice(unique_a_fams, len(unique_a_fams), replace=True)
        boot_b_fams = rng.choice(unique_b_fams, len(unique_b_fams), replace=True)

        boot_a_vals = []
        for f in boot_a_fams:
            fam_models = [k for k in group_a_values if MODEL_FAMILY_MAP.get(k, k) == f]
            if fam_models:
                boot_a_vals.append(np.mean([group_a_values[m].mean() for m in fam_models]))
        boot_b_vals = []
        for f in boot_b_fams:
            fam_models = [k for k in group_b_values if MODEL_FAMILY_MAP.get(k, k) == f]
            if fam_models:
                boot_b_vals.append(np.mean([group_b_values[m].mean() for m in fam_models]))

        if boot_a_vals and boot_b_vals:
            boot_pooled_std = np.sqrt((np.std(boot_a_vals)**2 + np.std(boot_b_vals)**2) / 2)
            boot_ds.append((np.mean(boot_a_vals) - np.mean(boot_b_vals)) / max(boot_pooled_std, 1e-8))

    boot_ds = np.array(boot_ds)
    p_val = (np.sum(np.abs(boot_ds) >= np.abs(d)) + 1) / (n_bootstrap + 1)

    return {
        "cohens_d": float(d),
        "ci_95_lower": float(np.percentile(boot_ds, 2.5)),
        "ci_95_upper": float(np.percentile(boot_ds, 97.5)),
        "p_value": float(p_val),
        "bootstrap_method": "family-block",
        "n_bootstrap": n_bootstrap,
    }


def main():
    parser = argparse.ArgumentParser(description="Cluster Permutation + Complete Spearman")
    config = Config()
    RESULT_DIR = getattr(config, 'RESULT_DIR', './')
    df_per_model_path = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation", "feature_space_metrics_summary_per_model.csv")

    parser.add_argument("--pca_csv", type=str, default=df_per_model_path,
                        help="PCA results CSV")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    config = Config()
    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Step4c_Cluster_Permutation"
    )
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("Cluster Permutation Analysis & Complete Spearman (P1-2/P1-3)")
    print(f"{'='*60}")

    # 加载数据
    df = pd.read_csv(args.pca_csv)
    # 自动检测列名: per-dataset CSV 使用 r1/R3, per-model CSV 使用 r1_mean/R3_mean
    candidate_cols = [c for c in df.columns
                      if c in ["r1", "r_1", "R3", "R_3", "H_var", "R_mean", "r1_mean", "R3_mean", "H_var_mean", "R_mean_mean"]]
    print(f"  Detected metric columns: {candidate_cols}")
    metric_cols = candidate_cols
    print(f"  Loaded {len(df)} rows, metrics: {metric_cols}")

    # ============================================================
    # 1. 完整 Spearman 矩阵
    # ============================================================
    print(f"\n--- Complete Spearman Matrix ---")
    spearman_result = compute_complete_spearman_matrix(df, metric_cols)

    # 打印矩阵
    print(f"\n  Spearman ρ (upper triangle):")
    for i, mi in enumerate(metric_cols):
        row_str = f"  {mi:20s}"
        for j, mj in enumerate(metric_cols):
            if i == j:
                row_str += "  1.00     "
            elif i < j:
                rho = spearman_result["rho_matrix"][i][j]
                p = spearman_result["p_matrix"][i][j]
                q = spearman_result["q_matrix_bh_fdr"][i][j]
                sig = "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""
                row_str += f"  {rho:.3f}{sig}  "
            else:
                row_str += "          "
        print(row_str)

    save_json(spearman_result, os.path.join(output_dir, "spearman_complete_matrix.json"))
    # Save as CSV
    spearman_csv_rows = []
    for i, mi in enumerate(metric_cols):
        for j, mj in enumerate(metric_cols):
            spearman_csv_rows.append({
                "metric_i": mi, "metric_j": mj,
                "rho": spearman_result["rho_matrix"][i][j],
                "p": spearman_result["p_matrix"][i][j],
                "q_bh_fdr": spearman_result["q_matrix_bh_fdr"][i][j],
                "ci_lower": spearman_result["ci_lower"][i][j],
                "ci_upper": spearman_result["ci_upper"][i][j],
            })
    save_csv(pd.DataFrame(spearman_csv_rows),
             os.path.join(output_dir, "spearman_complete_matrix.csv"))

    # ============================================================
    # 2. 聚类置换检验 (per-paradigm comparison)
    # ============================================================
    print(f"\n--- Cluster Permutation Tests ---")

    # 按 paradigm 分组
    paradigms = df["paradigm"].unique() if "paradigm" in df.columns else []
    print(f"  Paradigms found: {list(paradigms)}")

    # 注意: 这需要已有的按 group 汇总的数据。以下为框架代码。
    # 实际运行需要从原始 PCA CSV 构建 model_values。

    if "paradigm" in df.columns and "model" in df.columns:
        for metric_name in metric_cols:
            print(f"\n  Metric: {metric_name}")

            # 按 paradigm 分组
            groups = {}
            for paradigm in paradigms:
                group_models = df[df["paradigm"] == paradigm]["model"].unique()
                groups[paradigm] = {}
                for m in group_models:
                    model_data = df[df["model"] == m][metric_name].values
                    if len(model_data) > 0:
                        groups[paradigm][m] = model_data

            # 计算 Cohen's d (family-block bootstrap)
            group_pairs = list(combinations([p for p in paradigms if len(groups.get(p, {})) >= 2], 2))
            paradigm_effects = {}
            for p1, p2 in group_pairs:
                if p1 in groups and p2 in groups:
                    d_result = compute_cohens_d_with_family_ci(groups[p1], groups[p2])
                    paradigm_effects[f"{p1}_vs_{p2}"] = d_result
                    sig = "***" if d_result["p_value"] < 0.001 else "**" if d_result["p_value"] < 0.01 else "*" if d_result["p_value"] < 0.05 else "ns"
                    print(f"    {p1} vs {p2}: d={d_result['cohens_d']:.3f} "
                          f"[{d_result['ci_95_lower']:.3f}, {d_result['ci_95_upper']:.3f}] "
                          f"p={d_result['p_value']:.4f} {sig}")

            save_json(paradigm_effects,
                      os.path.join(output_dir, f"paradigm_effects_{metric_name}.json"))

    # ============================================================
    # 3. Model-block bootstrap 汇总
    # ============================================================
    print(f"\n--- Model-block Bootstrap ---")
    bootstrap_results = {}
    for metric_name in metric_cols:
        model_values = {}
        for model_key in df["model"].unique():
            vals = df[df["model"] == model_key][metric_name].values
            if len(vals) > 0:
                model_values[model_key] = vals

        if model_values:
            boot_result = model_block_bootstrap(model_values)
            # Family-block 版本（更保守）
            boot_result_family = family_block_bootstrap(model_values)
            bootstrap_results[metric_name] = {
                "model_block": boot_result,
                "family_block": boot_result_family,
            }

    save_json(bootstrap_results, os.path.join(output_dir, "bootstrap_results.json"))

    print(f"\n{'='*60}")
    print(f"✅ All results saved to: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
