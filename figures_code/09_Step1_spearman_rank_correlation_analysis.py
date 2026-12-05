# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
09_Step1：Spearman秩相关：PCA指标内部一致性
====================================================
功能:
  方案A (推荐, 正文): 模型级聚合 (5×5矩阵: r1_mean, R3_mean, H_var_mean, R_mean_mean, MMD)
  方案B (补充):     per-dataset级别 (4×4矩阵: r1, R3, H_var, R_mean)

输入: 09_Step0 生成的 df_per_model.csv / df_per_dataset.csv
输出: results/09_Step1_Spearman_rank_correlation/
      - spearman_correlation_matrix_A.csv
      - spearman_pvalue_matrix_A.csv
      - spearman_correlation_matrix_B.csv
      - spearman_pvalue_matrix_B.csv
      - spearman_heatmap_A.png / spearman_heatmap_B.png

对应文档: 实验流程_Pretraining_Paradigm_FeatureSpace.md §9.1
"""

from result_saver import save_both
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

from utils.config import Config, get_cmap

# Matplotlib font settings
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- Path configuration ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

config = Config()
RESULT_DIR = getattr(config, 'RESULT_DIR', './')
DPI = getattr(config, 'DPI', 300)

STEP0_DIR = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation")
OUTPUT_DIR = os.path.join(RESULT_DIR, "results", "09_Step1_Spearman_rank_correlation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load Step0 output."""
    df_per_model_path = os.path.join(STEP0_DIR, "feature_space_metrics_summary_per_model.csv")
    df_per_dataset_path = os.path.join(STEP0_DIR, "feature_space_metrics_summary_per_dataset.csv")

    if not os.path.exists(df_per_model_path):
        raise FileNotFoundError(
            f"未找到 {df_per_model_path}，请先运行 09_Step0_general_data_preparation.py"
        )

    df_per_model = pd.read_csv(df_per_model_path, encoding="utf-8-sig")
    df_per_dataset = pd.read_csv(df_per_dataset_path, encoding="utf-8-sig")
    return df_per_model, df_per_dataset


def compute_spearman_A(df_per_model):
    """
    Scheme A: model-level aggregation (26 observations x 5 metrics).
    Columns: r1_mean, R3_mean, H_var_mean, R_mean_mean, MMD.
    """
    metrics_cols = ["r1_mean", "R3_mean", "H_var_mean", "R_mean_mean", "MMD_mean"]

    # Drop NaN rows
    data = df_per_model[metrics_cols].dropna()
    n_valid = len(data)
    print(f"  方案A 有效观测数: {n_valid}/{len(df_per_model)}")
    if n_valid < 5:
        print("  [warn] small sample size; correlation estimates may be unstable")

    corr_matrix, p_matrix = spearmanr(data.values)
    # spearmanr may return a scalar or matrix; normalize to matrix
    if corr_matrix.ndim == 0:
        corr_matrix = np.array([[corr_matrix]])
        p_matrix = np.array([[p_matrix]])

    df_corr = pd.DataFrame(corr_matrix, index=metrics_cols, columns=metrics_cols)
    df_pval = pd.DataFrame(p_matrix, index=metrics_cols, columns=metrics_cols)
    return df_corr, df_pval


def compute_spearman_B(df_per_dataset):
    """
    Scheme B: per-dataset aggregation (234 observations x 4 metrics, no MMD).
    Columns: r1, R3, H_var, R_mean.
    """
    metrics_cols = ["r1", "R3", "H_var", "R_mean"]

    data = df_per_dataset[metrics_cols].dropna()
    n_valid = len(data)
    print(f"  方案B 有效观测数: {n_valid}/{len(df_per_dataset)}")

    corr_matrix, p_matrix = spearmanr(data.values)
    if corr_matrix.ndim == 0:
        corr_matrix = np.array([[corr_matrix]])
        p_matrix = np.array([[p_matrix]])

    df_corr = pd.DataFrame(corr_matrix, index=metrics_cols, columns=metrics_cols)
    df_pval = pd.DataFrame(p_matrix, index=metrics_cols, columns=metrics_cols)
    return df_corr, df_pval


def plot_spearman_heatmap(corr_df, pval_df, title, save_path, dpi=600):
    """Plot the Spearman correlation heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))

    # Annotate significance (*)
    annot = corr_df.copy().astype(str)
    for i in range(corr_df.shape[0]):
        for j in range(corr_df.shape[1]):
            val = corr_df.iloc[i, j]
            p = pval_df.iloc[i, j]
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
            annot.iloc[i, j] = f"{val:.3f}{stars}"

    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)

    sns.heatmap(
        corr_df,
        annot=annot.values,
        fmt="",
        mask=mask,
        cmap=get_cmap("diverging"),
        vmin=-1, vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Spearman ρ", "shrink": 0.8},
        ax=ax,
    )
    # Diagonal annotations
    # for idx in range(len(corr_df)):
    #     ax.text(idx + 0.5, idx + 0.5, "1.000", ha="center", va="center",
    #             fontsize=10, fontweight="bold")

    ax.set_title(title, fontsize=13, pad=18)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  热力图已保存: {save_path}")


def print_correlation_summary(df_corr, df_pval, label=""):
    """Print key correlation pairs."""
    print(f"\n  [{label}] 关键相关对:")
    cols = df_corr.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            rho = df_corr.iloc[i, j]
            p = df_pval.iloc[i, j]
            stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            significance = "strong" if abs(rho) > 0.7 else "moderate" if abs(rho) > 0.5 else "weak"
            print(f"    {cols[i]} vs {cols[j]}: ρ={rho:.4f} ({significance}, {stars})")


def generate_report(df_corr_A, df_pval_A, df_corr_B, df_pval_B):
    """Generate statistical report text."""
    report_path = os.path.join(OUTPUT_DIR, "spearman_rank_correlation_report.txt")
    lines = [
        "=" * 60,
        "Spearman rank correlation report (Section 9.1)",
        "=" * 60,
        "",
        "--- Scheme A: model-level aggregation (26 models x 5 metrics) ---",
    ]
    cols_A = df_corr_A.columns.tolist()
    for i in range(len(cols_A)):
        for j in range(i + 1, len(cols_A)):
            rho = df_corr_A.iloc[i, j]
            p = df_pval_A.iloc[i, j]
            lines.append(f"  {cols_A[i]:>15s} vs {cols_A[j]:>15s}: ρ={rho:.4f}, p={p:.2e}")

    lines.append("")
    lines.append("--- Scheme B: per-dataset (234 observations x 4 metrics, no MMD) ---")
    cols_B = df_corr_B.columns.tolist()
    for i in range(len(cols_B)):
        for j in range(i + 1, len(cols_B)):
            rho = df_corr_B.iloc[i, j]
            p = df_pval_B.iloc[i, j]
            lines.append(f"  {cols_B[i]:>15s} vs {cols_B[j]:>15s}: ρ={rho:.4f}, p={p:.2e}")

    lines.append("")
    lines.append("--- Decision rule ---")
    lines.append("  |rho| > 0.7 and p < 0.01: strong correlation and consistent metrics")
    lines.append("  Focus: correlation between r1 and R3")

    with open(report_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))
    print(f"\n  报告已保存: {report_path}")


def main():
    print("=" * 60)
    print("09_Step1: Spearman rank correlation - PCA metric consistency")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] 加载数据...")
    df_per_model, df_per_dataset = load_data()
    print(f"  df_per_model:   {df_per_model.shape}")
    print(f"  df_per_dataset: {df_per_dataset.shape}")

    # 2. Scheme A: model level
    print("\n[2/4] 方案A: 模型级聚合Spearman相关...")
    df_corr_A, df_pval_A = compute_spearman_A(df_per_model)
    print_correlation_summary(df_corr_A, df_pval_A, "Scheme A")

    # 3. Scheme B: per-dataset
    print("\n[3/4] 方案B: Per-dataset Spearman相关...")
    df_corr_B, df_pval_B = compute_spearman_B(df_per_dataset)
    print_correlation_summary(df_corr_B, df_pval_B, "Scheme B")

    # 4. Save and visualize
    print("\n[4/4] 保存结果与可视化...")

    # CSV
    df_corr_A.to_csv(os.path.join(OUTPUT_DIR, "spearman_rank_correlation_matrix_A.csv"),
                     encoding="utf-8-sig", float_format="%.6f")
    df_pval_A.to_csv(os.path.join(OUTPUT_DIR, "spearman_rank_pvalue_matrix_A.csv"),
                     encoding="utf-8-sig")
    df_corr_B.to_csv(os.path.join(OUTPUT_DIR, "spearman_rank_correlation_matrix_B.csv"),
                     encoding="utf-8-sig", float_format="%.6f")
    df_pval_B.to_csv(os.path.join(OUTPUT_DIR, "spearman_rank_pvalue_matrix_B.csv"),
                     encoding="utf-8-sig")

    # Heatmap
    plot_spearman_heatmap(
        df_corr_A, df_pval_A,
        title="Spearman Rank Correlation (Model-level, n=26)",
        save_path=os.path.join(OUTPUT_DIR, "spearman_rank__heatmap_A.png"),
        dpi=DPI,
    )
    plot_spearman_heatmap(
        df_corr_B, df_pval_B,
        title="Spearman Rank Correlation (Per-dataset, n=234)",
        save_path=os.path.join(OUTPUT_DIR, "spearman_rank__heatmap_B.png"),
        dpi=DPI,
    )

    # Report
    generate_report(df_corr_A, df_pval_A, df_corr_B, df_pval_B)

    print(f"\n{'=' * 60}")
    print("Done: 09_Step1.")
    print(f"📁 结果目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
