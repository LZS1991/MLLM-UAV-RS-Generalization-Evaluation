#!/usr/bin/env python3
"""
P0-5：投影保持分析重设计：用可辨识的 estimand 替代不可辨识的 MINE
===================================================================
核心问题: Z = PCA_64(F) 是 F 的确定性连续函数。
          理想连续情形下 I(Z;F) 无定义/无穷大。
          有限 MINE 值来自有限样本+网络容量+优化噪声，不可解释。

解决方案（三管齐下，按可靠性排序）:
  Option A (主指标): PCA 重建 R²
    - R² = 1 - ||F - F̂||²_F / ||F||²_F
    - 其中 F̂ = PCA_decode(PCA_encode(F)) = Z @ V^T + μ
    - 优势: 确定性、可解释、无训练、无超参
    - 解释: "保留了多少方差" (proportion of variance retained)

  Option B (辅助): 高斯互信息近似
    - I_gauss(Z;F) = 0.5 * log(det(Σ_F) / det(Σ_{F|Z}))
    - 假设 (Z,F) 联合高斯，有闭合形式的条件协方差
    - 优势: 可解释为信息论下界（高斯信道容量）
    - 劣势: 高斯假设可能不成立

  Option C (探索性): 噪声注入 MINE
    - Ẑ = Z + N(0, σ²I), sigma = 0.01/0.05/0.1
    - 此时 I(Ẑ;F) 是严格可辨识的（噪声信道）
    - 报告 I_σ 随 σ 变化的曲线
    - 优势: 与原始方法最接近，但 estimand 有明确定义
    - 劣势: 仍需要训练 MINE

  ** 不再计算两个下界之比 (IB_ratio) **
  ** 不再将 I(Z;F) 解释为压缩或信息效率 **

输入: {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy
输出: results/10_Step2d_Projection_Retention_Redesign/
      - pca_reconstruction_r2.json / .csv
      - gaussian_mi_approximation.json / .csv
      - noise_injected_mine.json (可选，需要GPU)

说明: MINE 重设计脚本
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
from scipy import linalg

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.data_loader import load_features
from utils.saver import save_json, save_csv
from utils.config import Config


# ============================================================
# Option A: PCA 重建 R² (主指标)
# ============================================================

def pca_reconstruction_r2(features: np.ndarray, n_components: int = 64) -> dict:
    """
    计算 PCA 投影后的重建误差。

    F̂ = Z @ V^T + μ
    R² = 1 - ||F - F̂||² / ||F - μ||²

    其中 F 的每一行减去 μ 后，||F - μ||² = total variance × N

    Parameters
    ----------
    features: (N, d) numpy array, 已 L2 归一化
    n_components: PCA 目标维度

    Returns
    -------
    dict:
    - R2: 重建 R² (越接近 1 越好)
    - explained_variance_ratio: 前 n_components 个主成分的累积方差占比
    - reconstruction_error_norm: ||F - F̂|| / ||F - μ||
    - n_components: int
    - n_samples: int
    - n_features: int
    """
    N, d = features.shape
    n_comp = min(n_components, N - 1, d)

    # 中心化
    mu = features.mean(axis=0, keepdims=True)
    F_centered = features - mu

    # SVD (数值更稳定)
    U, S, Vt = linalg.svd(F_centered, full_matrices=False)
    # F_centered = U @ diag(S) @ Vt

    # 投影到前 n_comp 维
    Z = U[:, :n_comp] * S[:n_comp]  # (N, n_comp) — PCA scores

    # 重建
    F_hat = Z @ Vt[:n_comp, :] + mu  # (N, d)

    # R²
    ss_total = np.sum((F_centered) ** 2)
    ss_residual = np.sum((features - F_hat) ** 2)
    R2 = 1.0 - ss_residual / max(ss_total, 1e-12)

    # 累积方差占比
    explained_var_ratio = np.sum(S[:n_comp] ** 2) / max(np.sum(S ** 2), 1e-12)

    # 相对重建误差
    rel_error = np.sqrt(ss_residual / max(ss_total, 1e-12))

    return {
        "R2": float(R2),
        "explained_variance_ratio": float(explained_var_ratio),
        "reconstruction_relative_error": float(rel_error),
        "n_components": n_comp,
        "n_samples": N,
        "n_features": d,
        "ss_total": float(ss_total),
        "ss_residual": float(ss_residual),
    }


def r2_sensitivity(features: np.ndarray,
                    n_components_list: list = [8, 16, 32, 64, 128]) -> dict:
    """
    R² 对 PCA 成分数的敏感性分析。

    返回不同 n_components 下的 R² 值，
    观察是否存在拐点或平台。
    """
    N, d = features.shape
    results = {}
    for n_comp in n_components_list:
        if n_comp > min(N - 1, d):
            continue
        r = pca_reconstruction_r2(features, n_comp)
        results[f"n{n_comp}"] = r
    return results


def compute_r2_all_models(config, models, datasets, n_components=64):
    """
    对所有 model×dataset 对计算 PCA 重建 R²。
    """
    all_results = {}

    for model_key in tqdm(models, desc="PCA Reconstruction R²"):
        model_results = {}
        for ds_name in datasets:
            try:
                features = load_features(model_key, ds_name, config)
                if features is None or features.shape[0] < 20:
                    continue
            except FileNotFoundError:
                continue

            r2 = pca_reconstruction_r2(features, n_components)
            model_results[ds_name] = r2

        if model_results:
            all_results[model_key] = model_results

    return all_results


# ============================================================
# Option B: 高斯互信息近似 (辅助)
# ============================================================

def gaussian_mi_approximation(features: np.ndarray, n_components: int = 64,
                               regularization: float = 1e-6) -> dict:
    """
    在高斯假设下近似 I(Z;F)。

    假设 (F, Z) 联合高斯分布:
    I(F;Z) = 0.5 * log( det(Σ_F) / det(Σ_{F|Z}) )

    其中 Σ_{F|Z} 是给定 Z 时 F 的条件协方差，
    在 PCA 投影下可以由残差方差估计。

    等价于:
    I(F;Z) = 0.5 * Σ_{i=1}^{k} log( λ_i / σ²_{residual,i} )
    其中 λ_i 是前 k 个特征值，σ²_{residual,i} 是条件方差。

    当只用 PCA 前 k 个主成分时:
    I(F;Z) ≈ 0.5 * Σ_{i=1}^{k} log( 1 + λ_i / σ²_noise )

    更直接的实现: 使用线性回归 F ~ Z 的 R² 转换:
    I(F;Z) = -0.5 * log(1 - R²_multivariate)
    """
    N, d = features.shape
    n_comp = min(n_components, N - 1, d)

    # 中心化
    mu = features.mean(axis=0, keepdims=True)
    F_centered = features - mu
    Sigma_F = (F_centered.T @ F_centered) / (N - 1)

    # PCA
    U, S, Vt = linalg.svd(F_centered, full_matrices=False)
    Z = U[:, :n_comp] * S[:n_comp]

    # 多元 R²: Z 能解释 F 的多少方差
    # F ≈ Z @ B (B = Vt[:n_comp]) → R² = 1 - ||F - Z@B||² / ||F||²
    B = Vt[:n_comp, :]
    F_hat = Z @ B
    ss_residual = np.sum((F_centered - F_hat) ** 2)
    ss_total = np.sum(F_centered ** 2)
    R2_multivariate = 1.0 - ss_residual / max(ss_total, 1e-12)

    # 高斯互信息: I = -0.5 * log(1 - R²)
    # 注意: 当 R² → 1 时 I → ∞，这是正确的（确定性关系 I = ∞）
    # 实际中我们报告数值，并注明接近 1 时的高斯假设可能不成立
    if R2_multivariate >= 1.0 - 1e-10:
        I_gauss = float("inf")
    else:
        I_gauss = -0.5 * np.log(max(1.0 - R2_multivariate, regularization))

    # 每个主成分的贡献
    per_component = {}
    for i in range(min(n_comp, 10)):
        # 第 i 个主成分的条件互信息
        eigenval = S[i] ** 2 / (N - 1)  # 第 i 个特征值
        residual_var = max(ss_residual / (d * N), regularization)
        # 单维度的 SNR → MI
        snr_i = eigenval / residual_var
        I_i = 0.5 * np.log(1.0 + snr_i)
        per_component[f"PC{i+1}"] = {
            "eigenvalue": float(eigenval),
            "explained_variance_ratio": float(eigenval / max(np.sum(S**2) / (N-1), 1e-12)),
            "SNR": float(snr_i),
            "I_gauss_contribution": float(I_i),
        }

    return {
        "I_gauss_approx": I_gauss if I_gauss != float("inf") else "inf",
        "R2_multivariate": float(R2_multivariate),
        "n_components": n_comp,
        "n_samples": N,
        "n_features": d,
        "per_component_contributions": per_component,
        "note": (
            "Gaussian MI approximation. I = -0.5*log(1-R²). "
            "When R² ≈ 1, I → ∞ reflecting deterministic relationship—not an estimator artifact. "
            "Use alongside R² for interpretation; the R² value is more directly interpretable."
        ),
    }


# ============================================================
# Option C: 噪声注入 MINE (探索性)
# ============================================================

def noise_injected_mine_estimator(features: np.ndarray,
                                   n_components: int = 64,
                                   noise_levels: list = None,
                                   hidden: int = 256,
                                   epochs: int = 200,
                                   patience: int = 30,
                                   device: str = "cuda") -> dict:
    """
    噪声注入 MINE: 向 PCA 投影添加高斯噪声使其成为噪声信道。

    此时 estimand 是 I(Ẑ;F) = I(Z+N(0,σ²);F) 不再是 ∞。

    报告多个噪声水平的结果，做外推分析。

    Parameters
    ----------
    features: (N,d) L2 归一化特征
    n_components: PCA 成分数
    noise_levels: 噪声标准差值列表 (相对于 Z 的标准差)
    """
    if noise_levels is None:
        noise_levels = [0.01, 0.05, 0.10, 0.20, 0.50]

    import torch
    import torch.nn as nn
    import torch.optim as optim

    N, d = features.shape
    n_comp = min(n_components, N - 1, d)

    # PCA
    mu = features.mean(axis=0, keepdims=True)
    F_centered = features - mu
    U, S, Vt = linalg.svd(F_centered, full_matrices=False)
    Z = U[:, :n_comp] * S[:n_comp]
    Z_std = Z.std()

    results = {}

    for sigma in noise_levels:
        noise_std = sigma * Z_std
        rng = np.random.RandomState(42)

        # 创建噪声注入版本
        Z_noisy = Z + rng.randn(*Z.shape) * noise_std

        # MINE 训练
        x = torch.tensor(features, dtype=torch.float32).to(device)
        y = torch.tensor(Z_noisy, dtype=torch.float32).to(device)

        class MINE(nn.Module):
            def __init__(self, dim_x, dim_y, hidden):
                super().__init__()
                self.T = nn.Sequential(
                    nn.Linear(dim_x + dim_y, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, hidden),
                    nn.ReLU(),
                    nn.Linear(hidden, 1),
                )
                for m in self.T:
                    if isinstance(m, nn.Linear):
                        nn.init.xavier_uniform_(m.weight)

            def forward(self, x, y, joint=True):
                bs = x.size(0)
                if joint:
                    xy = torch.cat([x, y], dim=1)
                else:
                    idx = torch.randperm(bs, device=y.device)
                    xy = torch.cat([x, y[idx]], dim=1)
                return self.T(xy)

            def estimate(self, x, y):
                T_j = self.forward(x, y, joint=True).mean()
                T_m = torch.exp(self.forward(x, y, joint=False)).mean()
                return T_j - torch.log(T_m + 1e-8)

        # 多 seed 训练
        seeds = [0, 42, 123]
        mi_values = []

        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            mine = MINE(d, n_comp, hidden).to(device)
            optimizer = optim.Adam(mine.parameters(), lr=1e-4)
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10)

            best_mi = -float("inf")
            patience_counter = 0

            idx_all = torch.randperm(N)
            n_train = int(0.7 * N)
            x_train, y_train = x[idx_all[:n_train]], y[idx_all[:n_train]]
            x_val, y_val = x[idx_all[n_train:]], y[idx_all[n_train:]]

            for epoch in range(epochs):
                mine.train()
                # Bootstrap batch
                batch_idx = torch.randint(0, n_train, (1024,))
                xb, yb = x_train[batch_idx], y_train[batch_idx]

                optimizer.zero_grad()
                T_joint = mine(xb, yb, joint=True).mean()
                T_marginal = torch.exp(mine(xb, yb, joint=False)).mean()
                loss = -(T_joint - torch.log(T_marginal + 1e-8))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mine.parameters(), 5.0)
                optimizer.step()

                # Validation
                mine.eval()
                with torch.no_grad():
                    mi_val = mine.estimate(x_val, y_val).item()
                scheduler.step(-mi_val)

                if mi_val > best_mi:
                    best_mi = mi_val
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        break

            mi_values.append(best_mi)

        results[f"sigma_{sigma}"] = {
            "noise_std": float(noise_std),
            "noise_relative": sigma,
            "mi_estimates": [float(v) for v in mi_values],
            "mi_mean": float(np.mean(mi_values)),
            "mi_std": float(np.std(mi_values)),
            "n_seeds": len(seeds),
        }

    # 外推: 噪声→0 极限
    sigmas = [noise_levels[i] for i in range(len(noise_levels)) if f"sigma_{noise_levels[i]}" in results]
    mi_means = [results[f"sigma_{s}"]["mi_mean"] for s in sigmas]

    if len(sigmas) >= 3:
        # 拟合 MI ≈ a - b*log(σ) (高斯信道缩放律)
        from scipy import stats as scipy_stats
        log_sigmas = np.log(sigmas)
        rho, p = scipy_stats.spearmanr(log_sigmas, mi_means)

        results["extrapolation"] = {
            "model": "MI ≈ a - b*log(σ)",
            "spearman_log_sigma_vs_mi": float(rho),
            "spearman_p": float(p),
            "note": (
                "As σ→0, MI diverges because F→Z becomes deterministic. "
                "The noise-injected MINE provides a regularized sequence of estimates. "
                "Do NOT extrapolate to σ=0; interpret at each σ level."
            ),
        }

    return results


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Projection-Retention Redesign (P0-5)")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--n_components", type=int, default=64,
                        help="PCA target dimension")
    parser.add_argument("--skip_mine", default=False,
                        help="Skip noise-injected MINE (requires GPU)")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                        help="Override model list (default: all from Config)")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Override dataset list")
    args = parser.parse_args()

    config = Config()
    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Step2d_Projection_Retention_Redesign"
    )
    os.makedirs(output_dir, exist_ok=True)

    models = args.models or list(config.VFM_MODELS.keys())
    datasets = args.datasets or config.CLS_IMAGE_NAMES
    n_components = args.n_components

    print(f"\n{'='*60}")
    print("P0-5: Projection-Retention Redesign")
    print(f"Models: {len(models)}, Datasets: {len(datasets)}")
    print(f"PCA components: {n_components}")
    print(f"{'='*60}")

    # ============================================================
    # Option A: PCA 重建 R²
    # ============================================================
    print(f"\n{'='*60}")
    print("Option A: PCA Reconstruction R² (primary metric)")
    print(f"{'='*60}")

    r2_results = compute_r2_all_models(config, models, datasets, n_components)

    # 汇总
    r2_summary = []
    for model_key, model_data in r2_results.items():
        avg_r2 = np.mean([v["R2"] for v in model_data.values()])
        avg_evr = np.mean([v["explained_variance_ratio"] for v in model_data.values()])
        avg_rel_err = np.mean([v["reconstruction_relative_error"] for v in model_data.values()])
        paradigm = config.VFM_MODELS.get(model_key, {}).get("paradigm", "Unknown")
        domain = config.VFM_MODELS.get(model_key, {}).get("domain", "Unknown")

        r2_summary.append({
            "model": model_key,
            "paradigm": paradigm,
            "domain": domain,
            "n_datasets": len(model_data),
            "PCA_R2_mean": avg_r2,
            "PCA_R2_std": np.std([v["R2"] for v in model_data.values()]),
            "explained_var_ratio_mean": avg_evr,
            "reconstruction_rel_error_mean": avg_rel_err,
        })

    r2_df = pd.DataFrame(r2_summary).sort_values("PCA_R2_mean", ascending=False)
    print(f"\n  PCA Reconstruction R² (Top 10):")
    print(r2_df.head(10)[["model", "paradigm", "domain", "PCA_R2_mean", "explained_var_ratio_mean"]].to_string(index=False))

    # 按 paradigm×domain 分组
    r2_group = r2_df.groupby(["paradigm", "domain"]).agg(
        mean_R2=("PCA_R2_mean", "mean"),
        std_R2=("PCA_R2_mean", "std"),
        n_models=("model", "count"),
    ).reset_index()
    print(f"\n  R² by Paradigm×Domain:")
    print(r2_group.to_string(index=False))

    save_json(r2_results, os.path.join(output_dir, "pca_reconstruction_r2.json"))
    save_csv(r2_df, os.path.join(output_dir, "pca_reconstruction_r2_summary.csv"))

    # R² 敏感性分析（对前3个代表性模型）
    print(f"\n  R² Sensitivity (n_components = 8,16,32,64,128) — top 3 models:")
    for model_key in r2_df.head(3)["model"]:
        if model_key not in r2_results:
            continue
        first_ds = list(r2_results[model_key].keys())[0]
        try:
            features = load_features(model_key, first_ds, config)
            sens = r2_sensitivity(features)
            r2_vals = {k: f"{v['R2']:.4f}" for k, v in sens.items()}
            print(f"    {model_key}: {r2_vals}")
        except Exception:
            continue

    # ============================================================
    # Option B: 高斯互信息近似
    # ============================================================
    print(f"\n{'='*60}")
    print("Option B: Gaussian MI Approximation (auxiliary)")
    print(f"{'='*60}")

    gauss_results = {}
    for model_key in tqdm(models[:15], desc="Gaussian MI"):  # 子集加速
        model_data = {}
        for ds_name in datasets:
            try:
                features = load_features(model_key, ds_name, config)
                if features.shape[0] < 20:
                    continue
            except FileNotFoundError:
                continue
            model_data[ds_name] = gaussian_mi_approximation(features, n_components)

        if model_data:
            gauss_results[model_key] = model_data

    # 打印几个代表模型的结果
    print(f"\n  Gaussian MI (first 3 models, first dataset):")
    for model_key in list(gauss_results.keys())[:3]:
        first_ds = list(gauss_results[model_key].keys())[0]
        r = gauss_results[model_key][first_ds]
        ig = r["I_gauss_approx"]
        print(f"    {model_key}: I_gauss={ig}, R²={r['R2_multivariate']:.4f}, "
              f"I_PC1={r['per_component_contributions'].get('PC1', {}).get('I_gauss_contribution', 'N/A')}")

    save_json(gauss_results, os.path.join(output_dir, "gaussian_mi_approximation.json"))

    # ============================================================
    # Option C: 噪声注入 MINE (可选)
    # ============================================================
    if not args.skip_mine:
        print(f"\n{'='*60}")
        print("Option C: Noise-Injected MINE (exploratory)")
        print(f"{'='*60}")

        # 仅对 3个代表性模型 × 1个数据集运行
        mine_results = {}
        rep_models = r2_df.head(3)["model"].tolist()
        for model_key in rep_models:
            ds_name = datasets[0]
            try:
                features = load_features(model_key, ds_name, config)
            except FileNotFoundError:
                continue
            print(f"  {model_key}/{ds_name}...")
            result = noise_injected_mine_estimator(features, n_components)
            mine_results[f"{model_key}/{ds_name}"] = result

        save_json(mine_results, os.path.join(output_dir, "noise_injected_mine.json"))

    print(f"\n{'='*60}")
    print(f"✅ Results saved to: {output_dir}")
    print(f"   Key files:")
    print(f"   - pca_reconstruction_r2.json (PRIMARY)")
    print(f"   - pca_reconstruction_r2_summary.csv")
    print(f"   - gaussian_mi_approximation.json (AUXILIARY)")
    if not args.skip_mine:
        print(f"   - noise_injected_mine.json (EXPLORATORY)")
    print(f"{'='*60}")

    print(f"\n📝 Interpretation guide:")
    print(f"   R² > 0.95: PCA 64-dim projection retains >95% of feature variance")
    print(f"   R² < 0.80: PCA projection loses substantial information")
    print(f"   Compare R² across model groups to assess projection retention differences")
    print(f"   Gaussian MI provides an information-theoretic interpretation of the same R²")
    print(f"   Noise-injected MINE at σ=0.05 is the most comparable to original MINE")


if __name__ == "__main__":
    main()
