# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import itertools

import config
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
import pandas as pd
from tqdm import tqdm

from utils.config import Config, get_colors
config = Config()

# Matplotlib font settings
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 优先用支持全符号的字体
plt.rcParams['axes.unicode_minus'] = False

# -------------------------- Global configuration --------------------------
FEATURE_ROOT = config.RESULT_DIR + "cache/00_Step1_VFM_classification_extraction_features/"
SAVE_DIR = config.RESULT_DIR + "results/05_Step2_cross_dataset_PCA_comparison/"
PCA_N_COMPONENTS = 2  # 控制最终保存/可视化的PC维度数量（如绘图用2维）
PCA_COMPONENTS_FOR_COMPARISON = 2  # 控制参与跨数据集PCA对比的PC维度数量


# -------------------------- MMD computation --------------------------
def compute_mmd(X_A, X_B):
    """
    计算两个分布之间的最大均值差异(MMD)
    MMD2(X_A, X_B) = ||μ_A - μ_B||² + Tr(C_A + C_B - 2(C_A·C_B)^{1/2})
    """
    mu_A = X_A.mean(axis=0)
    mu_B = X_B.mean(axis=0)

    C_A = np.cov(X_A, rowvar=False)
    C_B = np.cov(X_B, rowvar=False)

    mean_diff_sq = np.sum((mu_A - mu_B) ** 2)
    from scipy.linalg import sqrtm
    C_prod = C_A @ C_B
    sqrt_C_prod = sqrtm(C_prod)
    trace_term = np.trace(C_A) + np.trace(C_B) - 2 * np.real(np.trace(sqrt_C_prod))

    mmd_squared = mean_diff_sq + trace_term
    return mmd_squared


# -------------------------- Core utilities (PCA dimension parameters) --------------------------
def load_pair_features(d1, d2, model_key):
    path1 = os.path.join(FEATURE_ROOT, f"{model_key}_{d1}_feat.npy")
    path2 = os.path.join(FEATURE_ROOT, f"{model_key}_{d2}_feat.npy")
    feat1 = np.load(path1)
    feat2 = np.load(path2)

    all_feat = np.concatenate([feat1, feat2], axis=0)
    scaler = StandardScaler()
    all_feat_scaled = scaler.fit_transform(all_feat)
    feat1_scaled = all_feat_scaled[:len(feat1)]
    feat2_scaled = all_feat_scaled[len(feat1):]
    return feat1_scaled, feat2_scaled


def pair_pca(feat1_scaled, feat2_scaled):
    # Run PCA with the comparison dimensions
    pca = PCA(n_components=PCA_COMPONENTS_FOR_COMPARISON)
    feat1_pca = pca.fit_transform(feat1_scaled)
    feat2_pca = pca.transform(feat2_scaled)

    joint_feat = np.concatenate([feat1_scaled, feat2_scaled], 0)
    joint_pca = PCA(n_components=PCA_COMPONENTS_FOR_COMPARISON)
    joint_pca_all = joint_pca.fit_transform(joint_feat)

    joint1 = joint_pca_all[:len(feat1_scaled)]
    joint2 = joint_pca_all[len(feat1_scaled):]

    # If plot dimensions < comparison dimensions, use the first N
    if PCA_N_COMPONENTS < PCA_COMPONENTS_FOR_COMPARISON:
        feat1_pca = feat1_pca[:, :PCA_N_COMPONENTS]
        feat2_pca = feat2_pca[:, :PCA_N_COMPONENTS]
        joint1 = joint1[:, :PCA_N_COMPONENTS]
        joint2 = joint2[:, :PCA_N_COMPONENTS]

    return feat1_pca, feat2_pca, joint1, joint2, pca, joint_pca


def load_all_dataset_features(model_key):
    all_feats = []
    sample_counts = []
    for ds in DATASETS:
        path = os.path.join(FEATURE_ROOT, f"{model_key}_{ds}_feat.npy")
        feat = np.load(path)
        feat = np.load(path)
        all_feats.append(feat)
        sample_counts.append(len(feat))

    all_concat = np.concatenate(all_feats, axis=0)
    scaler = StandardScaler()
    all_scaled = scaler.fit_transform(all_concat)

    split_feats = []
    idx = 0
    for cnt in sample_counts:
        split_feats.append(all_scaled[idx:idx + cnt])
        idx += cnt
    return split_feats


def plot_multi_dataset(pca_list, labels, save_path, title, dpi=600):
    plt.figure(figsize=(10, 8))
    if len(pca_list) == 2:
        colors = get_colors(2)
    else:
        colors = get_colors(len(pca_list))

    for i, (feat, label, c) in enumerate(zip(pca_list, labels, colors)):
        # Use only the first two saved dimensions for 2D plots
        plt.scatter(feat[:, 0], feat[:, 1], alpha=0.6, s=15, label=label, color=c)

    plt.title(title, fontsize=12)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    save_both(plt, save_path, dpi=dpi)
    plt.close()


# -------------------------- Main function (updated parameters) --------------------------
if __name__ == "__main__":
    os.makedirs(SAVE_DIR, exist_ok=True)
    config = Config()

    DATASETS = config.CLS_IMAGE_NAMES
    MODEL_CONFIGS = config.VFM_MODELS
    DATASET_PAIRS = list(itertools.combinations(DATASETS, 2))

    summary_cols = [
        "model_name", "pair", "type", "PC1", "PC2", "total_var",
        "mmd", "pca_result_path", "scores_A_path", "scores_B_path", "source_merged_path"
    ]
    variance_summary = {col: [] for col in summary_cols}

    for model_key, model_cfg in tqdm(MODEL_CONFIGS.items(), desc="Overall progress: model processing"):
        for d1, d2 in tqdm(DATASET_PAIRS, desc=f"{model_key} | 数据集配对", leave=False):
            f1, f2 = load_pair_features(d1, d2, model_key)
            mmd_value = compute_mmd(f1, f2)
            p1, p2, j1, j2, pca_model, joint_pca_model = pair_pca(f1, f2)

            pca_result = {"mapped": {"d1": p1, "d2": p2}, "joint": {"d1": j1, "d2": j2}}
            scores_A = {"mapped": p1, "joint": j1}
            scores_B = {"mapped": p2, "joint": j2}
            source_merged = np.concatenate([f1, f2], axis=0)

            model_pair_dir = os.path.join(SAVE_DIR, model_key, f"{d1}_vs_{d2}")
            os.makedirs(model_pair_dir, exist_ok=True)

            np.save(os.path.join(model_pair_dir, "pca_result_mapped_d1.npy"), p1)
            np.save(os.path.join(model_pair_dir, "pca_result_mapped_d2.npy"), p2)
            np.save(os.path.join(model_pair_dir, "pca_result_joint_d1.npy"), j1)
            np.save(os.path.join(model_pair_dir, "pca_result_joint_d2.npy"), j2)
            np.save(os.path.join(model_pair_dir, "scores_A.npy"), scores_A)
            np.save(os.path.join(model_pair_dir, "scores_B.npy"), scores_B)
            np.save(os.path.join(model_pair_dir, "source_merged.npy"), source_merged)

            pca_result_path = model_pair_dir
            scores_A_path = os.path.join(model_pair_dir, "scores_A.npy")
            scores_B_path = os.path.join(model_pair_dir, "scores_B.npy")
            source_merged_path = os.path.join(model_pair_dir, "source_merged.npy")

# Use variance of comparison dimensions (first two if >2)
            var_p = pca_model.explained_variance_ratio_
            var_j = joint_pca_model.explained_variance_ratio_

            # Keep only the first two dimensions in the summary
            var_p_vis = var_p[:PCA_N_COMPONENTS] if len(var_p) >= PCA_N_COMPONENTS else var_p
            var_j_vis = var_j[:PCA_N_COMPONENTS] if len(var_j) >= PCA_N_COMPONENTS else var_j

            # Mapped PCA
            variance_summary["model_name"].append(model_key)
            variance_summary["pair"].append(f"{d1}_vs_{d2}")
            variance_summary["type"].append("Mapped PCA")
            variance_summary["PC1"].append(round(var_p_vis[0], 4) if len(var_p_vis) >= 1 else 0.0)
            variance_summary["PC2"].append(round(var_p_vis[1], 4) if len(var_p_vis) >= 2 else 0.0)
            variance_summary["total_var"].append(round(sum(var_p_vis), 4))
            variance_summary["mmd"].append(round(mmd_value, 6))
            variance_summary["pca_result_path"].append(pca_result_path)
            variance_summary["scores_A_path"].append(scores_A_path)
            variance_summary["scores_B_path"].append(scores_B_path)
            variance_summary["source_merged_path"].append(source_merged_path)

            # Joint PCA
            variance_summary["model_name"].append(model_key)
            variance_summary["pair"].append(f"{d1}_vs_{d2}")
            variance_summary["type"].append("Joint PCA")
            variance_summary["PC1"].append(round(var_j_vis[0], 4) if len(var_j_vis) >= 1 else 0.0)
            variance_summary["PC2"].append(round(var_j_vis[1], 4) if len(var_j_vis) >= 2 else 0.0)
            variance_summary["total_var"].append(round(sum(var_j_vis), 4))
            variance_summary["mmd"].append(round(mmd_value, 6))
            variance_summary["pca_result_path"].append(pca_result_path)
            variance_summary["scores_A_path"].append(scores_A_path)
            variance_summary["scores_B_path"].append(scores_B_path)
            variance_summary["source_merged_path"].append(source_merged_path)

            # Plotting (always use 2D visualization)
            plot_multi_dataset(
                [p1, p2], [d1, d2],
                os.path.join(SAVE_DIR, model_key, f"{model_key}_{d1}_vs_{d2}_mapped.png"),
                f"{model_key} | {d1}→{d2} Mapped PCA Space (MMD2={mmd_value:.4f})", config.DPI
            )
            plot_multi_dataset(
                [j1, j2], [d1, d2],
                os.path.join(SAVE_DIR, model_key, f"{model_key}_{d1}_vs_{d2}_joint.png"),
                f"{model_key} | {d1}_vs_{d2} Joint PCA Space (MMD2={mmd_value:.4f})", config.DPI
            )

        # Joint PCA over all datasets
        all_scaled_feats = load_all_dataset_features(model_key)
        all_concat = np.concatenate(all_scaled_feats, axis=0)
        full_pca = PCA(n_components=PCA_COMPONENTS_FOR_COMPARISON)  # 使用对比维度
        all_pca_results = full_pca.fit_transform(all_concat)

        # Truncate to saved dimensions for plotting
        if PCA_N_COMPONENTS < PCA_COMPONENTS_FOR_COMPARISON:
            all_pca_results = all_pca_results[:, :PCA_N_COMPONENTS]

        split_pca = []
        idx = 0
        for feat in all_scaled_feats:
            split_pca.append(all_pca_results[idx:idx + len(feat)])
            idx += len(feat)

        plot_multi_dataset(
            split_pca, DATASETS,
            os.path.join(SAVE_DIR, model_key, f"{model_key}_all_datasets_joint_pca.png"),
            f"{model_key} | 全部{len(DATASETS)}个数据集 联合PCA空间"
        )

        # Variance across all datasets
        var_full = full_pca.explained_variance_ratio_
        var_full_vis = var_full[:PCA_N_COMPONENTS] if len(var_full) >= PCA_N_COMPONENTS else var_full

        variance_summary["model_name"].append(model_key)
        variance_summary["pair"].append("all_datasets")
        variance_summary["type"].append("Full-joint PCA")
        variance_summary["PC1"].append(round(var_full_vis[0], 4) if len(var_full_vis) >= 1 else 0.0)
        variance_summary["PC2"].append(round(var_full_vis[1], 4) if len(var_full_vis) >= 2 else 0.0)
        variance_summary["total_var"].append(round(sum(var_full_vis), 4))
        variance_summary["mmd"].append(np.nan)
        variance_summary["pca_result_path"].append(os.path.join(SAVE_DIR, model_key, "all_datasets"))
        variance_summary["scores_A_path"].append(np.nan)
        variance_summary["scores_B_path"].append(np.nan)
        variance_summary["source_merged_path"].append(
            os.path.join(SAVE_DIR, model_key, "all_datasets", "source_merged.npy"))

        all_ds_dir = os.path.join(SAVE_DIR, model_key, "all_datasets")
        os.makedirs(all_ds_dir, exist_ok=True)
        np.save(os.path.join(all_ds_dir, "source_merged.npy"), all_concat)

    summary_path = os.path.join(SAVE_DIR, "multi_dataset_pca_var_mmd_summary.csv")
    pd.DataFrame(variance_summary).to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"\n✅ 全部处理完成！无字体警告！")
    print(f"📊 汇总表：{summary_path}")
    print(f"🔧 参与跨数据集对比的PCA维度数：{PCA_COMPONENTS_FOR_COMPARISON}")
    print(f"🔧 最终保存/可视化的PCA维度数：{PCA_N_COMPONENTS}")