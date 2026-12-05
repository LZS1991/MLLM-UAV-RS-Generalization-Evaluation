# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
09_Step4: Wilcoxon 符号秩检验，配对模型比较（多校正）
================================================
处理要点:
1. 从 statsmodels 导入 multipletests
2. 使用全局 ALPHA 显著性水平
3. 添加依赖检查和自动提示

功能:
  对预定义的范式解耦对(P1-P3)和域解耦对(D1-D6)进行配对Wilcoxon检验,
  验证不同范式/域在R3指标上是否存在统计显著差异。
  支持Bonferroni、Holm-Bonferroni、Benjamini-Hochberg (FDR)三种多重比较校正

输入:  09_Step0 生成的 df_per_dataset.csv
输出:  results/09_Step4_Wilcoxon_signed_rank_test/
       - wilcoxon_results_multiple_corrections.csv  (含所有校正结果的汇总表)
       - wilcoxon_report_multiple_corrections.txt   (多校正方法报告)
       - wilcoxon_{label}_{correction}.png          (各校正方法的配对差值图)

对应文档: 实验流程_Pretraining_Paradigm_FeatureSpace.md §9.4
"""

from result_saver import save_both
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon

# -------------------------- Dependency checks and imports --------------------------
try:
    from statsmodels.stats.multitest import multipletests
except ImportError:
    print("Error: statsmodels is not installed.")
    print("Install with: pip install statsmodels>=0.14.0")
    sys.exit(1)

# Matplotlib font settings
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- Path configuration ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

try:
    from utils.config import Config, PRIMARY

    config = Config()
    RESULT_DIR = getattr(config, 'RESULT_DIR', './')
    DPI = getattr(config, 'DPI', 300)
except ImportError:
    RESULT_DIR = './'
    DPI = 300
    PRIMARY = ["#0072B2", "#E69F00", "#009E73", "#D55E00"]

STEP0_DIR = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation")
OUTPUT_DIR = os.path.join(RESULT_DIR, "results", "09_Step4_Wilcoxon_signed_rank_test")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Pair definitions (v4.1) ----------
# v4.1 (2026-09-16): two model_a values aligned with S20.4_wilcoxon.csv
#   D2: "microsoft-beit-large"  -> "facebook-vit-mae-large"
#       Published r1/R3/H_var over 6 datasets match facebook-vit-mae-large exactly
#       (max|delta| = 0.0005), inconsistent with microsoft-beit-large (max|delta| = 0.144).
#   D4: "microsoft-swinv2-large" -> "microsoft-swinv2-base"
#       Recomputed from the same source: swinv2-base matches 6/6 (max|delta| = 0.0004), swinv2-large 0/6 (max|delta| = 0.040).
#       detail records "(Large)" as "(Base)"; both sides of this pair use Base scale.
#   D6 uses "microsoft-beit-large" (Natural-MIM vs RS-General-MIM),
#   distinct from D2 and absent from the published tables; do not change.
PAIRED_COMPARISONS = [
    # ========== Paradigm decoupling (natural scenes, ViT-Base) ==========
    {
        "label": "P1",
        "model_a": "DINOv3-ViT-Base-lvd1689m",  # SS-Discriminative
        "model_b": "microsoft-beit-base",  # MIM
        "type": "paradigm",
        "detail": "SS-Disc vs MIM (Natural+ViT-B)",
        "hypothesis": "SS-Disc R3 != MIM R3",
    },
    {
        "label": "P2",
        "model_a": "DINOv3-ViT-Base-lvd1689m",  # SS-Discriminative
        "model_b": "google-vit-base",  # Supervised
        "type": "paradigm",
        "detail": "SS-Disc vs Supervised (Natural+ViT-B)",
        "hypothesis": "SS-Disc R3 != Supervised R3",
    },
    {
        "label": "P3",
        "model_a": "microsoft-beit-base",  # MIM
        "model_b": "google-vit-base",  # Supervised
        "type": "paradigm",
        "detail": "MIM vs Supervised (Natural+ViT-B)",
        "hypothesis": "MIM R3 != Supervised R3",
    },

    # ========== Domain decoupling ==========
    {
        "label": "D1",
        "model_a": "DINOv3-ViT-Large-lvd1689m",  # Natural
        "model_b": "DINOv3-ViT-Large-sat493m",  # RemoteSensingSat
        "type": "domain",
        "detail": "Natural vs RS-Sat (SS-Disc+ViT-L)",
        "hypothesis": "Natural R3 != RS-Sat R3",
    },
    {
        "label": "D2",
        "model_a": "facebook-vit-mae-large",  # Natural-MIM (MAE-L, ViT-L)
        "model_b": "SelectiveMAE-ViT-Large-13M",  # RS-Sat-MIM
        "type": "domain",
        "detail": "Natural-MIM vs RS-Sat-MIM (ViT-L)",
        "hypothesis": "Natural-MIM R3 != RS-Sat-MIM R3",
    },
    {
        "label": "D3",
        "model_a": "microsoft-swinv2-base",  # Natural-Sup
        "model_b": "Sentinel2_SwinB_SI_RGB",  # RS-Sat-Sup
        "type": "domain",
        "detail": "Natural-Sup vs RS-Sat-Sup (Swin-B)",
        "hypothesis": "Natural-Sup R3 != RS-Sat-Sup R3",
    },
    {
        "label": "D4",
        "model_a": "microsoft-swinv2-base",  # Natural-Sup (Swin-B, same scale as model_b)
        "model_b": "Aerial_SwinB_SI",  # RS-Aerial-Sup (Base)
        "type": "domain",
        "detail": "Natural-Sup (Base) vs Aerial-Sup (Base) (Swin)",
        "hypothesis": "Natural-Sup R3 != Aerial-Sup R3",
    },
    {
        "label": "D5",
        "model_a": "google-vit-base",  # Natural-Sup
        "model_b": "MTP_ViT_B_RVSA",  # RemoteSensing-Sup
        "type": "domain",
        "detail": "Natural-Sup vs RS-General-Sup (ViT-B)",
        "hypothesis": "Natural-Sup R3 != RS-General-Sup R3",
    },
    {
        "label": "D6",
        "model_a": "microsoft-beit-large",  # Natural-MIM
        "model_b": "MTP_ViT_L_MAE",  # RemoteSensing-MIM
        "type": "domain",
        "detail": "Natural-MIM vs RS-General-MIM (ViT-L)",
        "hypothesis": "Natural-MIM R3 != RS-General-MIM R3",
    },
]

# Evaluation metric list
TEST_METRICS = ["r1", "R3", "H_var", "R_mean"]
ALPHA = 0.05  # 全局显著性水平


def load_data():
    """Load df_per_dataset."""
    candidates = [
        os.path.join(STEP0_DIR, "feature_space_metrics_summary_per_dataset.csv"),
        os.path.join(PROJECT_ROOT, "feature_space_metrics_summary_per_dataset.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"  从 {path} 加载数据")
            return pd.read_csv(path, encoding="utf-8-sig")
    raise FileNotFoundError(
        f"未找到 feature_space_metrics_summary_per_dataset.csv，"
        f"请先运行 09_Step0_general_data_preparation.py\n"
        f"已搜索: {candidates}"
    )


def paired_wilcoxon_test(model_a_values, model_b_values, alpha=ALPHA):
    """
    Paired Wilcoxon signed-rank test.

    Args:
        model_a_values: values for model A, shape (n_datasets,).
        model_b_values: values for model B, shape (n_datasets,).
        alpha: significance level.

    Returns:
        dict with statistic, p_value, n_pairs, n_valid_pairs, warning.
    """
    diff = model_a_values - model_b_values
    non_zero = diff[diff != 0]

    if len(non_zero) < 5:
        result = {
            "statistic": np.nan,
            "p_value": np.nan,
            "n_pairs": len(model_a_values),
            "n_valid_pairs": len(non_zero),
            "warning": f"valid pairs ({len(non_zero)}) < 5, insufficient",
        }
        return result, diff

    statistic, p_value = wilcoxon(non_zero, alternative="two-sided")

    result = {
        "statistic": statistic,
        "p_value": p_value,
        "n_pairs": len(model_a_values),
        "n_valid_pairs": len(non_zero),
        "warning": "",
    }
    return result, diff


def get_paired_values(df, model_a_name, model_b_name, metric):
    """
    Get paired values for two models on shared datasets.
    """
    ds_a = df[df["model"] == model_a_name][["dataset", metric]].dropna()
    ds_b = df[df["model"] == model_b_name][["dataset", metric]].dropna()

    merged = pd.merge(ds_a, ds_b, on="dataset", suffixes=("_a", "_b"))
    if len(merged) == 0:
        return np.array([]), np.array([]), []

    values_a = merged[f"{metric}_a"].values
    values_b = merged[f"{metric}_b"].values
    datasets = merged["dataset"].tolist()
    return values_a, values_b, datasets


def run_all_tests(df, test_metrics=TEST_METRICS):
    """Run Wilcoxon tests for all pair-by-metric combinations."""
    all_results = []

    for comp in PAIRED_COMPARISONS:
        model_a_name = comp["model_a"]
        model_b_name = comp["model_b"]

        if model_a_name not in df["model"].values:
            print(f"  [跳过] {comp['label']}: {model_a_name} 不在数据中")
            continue
        if model_b_name not in df["model"].values:
            print(f"  [跳过] {comp['label']}: {model_b_name} 不在数据中")
            continue

        for metric in test_metrics:
            values_a, values_b, datasets = get_paired_values(
                df, model_a_name, model_b_name, metric
            )

            if len(values_a) < 1:
                print(f"  [跳过] {comp['label']}/{metric}: 无配对数据")
                continue

            result, diffs = paired_wilcoxon_test(values_a, values_b)

# Use the global ALPHA
            significant_uncorrected = (
                result["p_value"] < ALPHA
                if not np.isnan(result["p_value"])
                else False
            )

            row = {
                "comparison": comp["label"],
                "type": comp["type"],
                "detail": comp["detail"],
                "hypothesis": comp["hypothesis"],
                "metric": metric,
                "model_a": model_a_name,
                "model_b": model_b_name,
                "mean_a": round(np.mean(values_a), 6),
                "mean_b": round(np.mean(values_b), 6),
                "mean_diff": round(np.mean(diffs), 6),
                "median_diff": round(np.median(diffs), 6),
                **{k: v for k, v in result.items()},
                "significant_uncorrected": significant_uncorrected,
            }
            all_results.append(row)

    return pd.DataFrame(all_results)


def apply_multiple_corrections(results_df, alpha=ALPHA):
    """
    Apply Bonferroni, Holm-Bonferroni and Benjamini-Hochberg (FDR)
    corrections to p-values of all metrics within each comparison.
    """
    results_df = results_df.copy()
    # Initialize correction columns
    correction_cols = {
        "p_bonferroni": np.nan,
        "p_holm_bonferroni": np.nan,
        "p_bh_fdr": np.nan,
        "significant_bonferroni": False,
        "significant_holm": False,
        "significant_bh": False,
    }
    for col, val in correction_cols.items():
        results_df[col] = val

    for comp_label in results_df["comparison"].unique():
        mask = results_df["comparison"] == comp_label
        p_values = results_df.loc[mask, "p_value"].values
        valid_mask = ~np.isnan(p_values)
        valid_p = p_values[valid_mask]
        valid_indices = results_df[mask].index[valid_mask]

        if len(valid_p) == 0:
            continue

        # Apply three corrections
        bonferroni_res = multipletests(valid_p, alpha=alpha, method='bonferroni')
        holm_res = multipletests(valid_p, alpha=alpha, method='holm')
        bh_res = multipletests(valid_p, alpha=alpha, method='fdr_bh')

        # Assign corrected p-values and significance
        results_df.loc[valid_indices, "p_bonferroni"] = bonferroni_res[1]
        results_df.loc[valid_indices, "p_holm_bonferroni"] = holm_res[1]
        results_df.loc[valid_indices, "p_bh_fdr"] = bh_res[1]

        results_df.loc[valid_indices, "significant_bonferroni"] = bonferroni_res[0]
        results_df.loc[valid_indices, "significant_holm"] = holm_res[0]
        results_df.loc[valid_indices, "significant_bh"] = bh_res[0]

    # Retain original behavior (Bonferroni by default)
    results_df["p_corrected"] = results_df["p_bonferroni"]
    results_df["significant"] = results_df["significant_bonferroni"]

    return results_df


def plot_paired_differences(results_df, dpi=600, correction_method="bh_fdr"):
    """
    为每一个配对绘制柱状图，标注指定校正方法的显著性
    correction_method: bonferroni / holm_bonferroni / bh_fdr
    """
    # Correction method mapping
    corr_col_map = {
        "bonferroni": "p_bonferroni",
        "holm_bonferroni": "p_holm_bonferroni",
        "bh_fdr": "p_bh_fdr"
    }
    sig_col_map = {
        "bonferroni": "significant_bonferroni",
        "holm_bonferroni": "significant_holm",
        "bh_fdr": "significant_bh"
    }
    if correction_method not in corr_col_map:
        raise ValueError(f"无效的校正方法，可选: {list(corr_col_map.keys())}")

    p_col = corr_col_map[correction_method]
    sig_col = sig_col_map[correction_method]
    n_metrics = len(TEST_METRICS)
    width = 0.3
    x = np.arange(n_metrics)

    for comp in PAIRED_COMPARISONS:
        comp_label = comp["label"]
        comp_results = results_df[results_df["comparison"] == comp_label]
        if len(comp_results) == 0:
            continue

        fig, ax = plt.subplots(figsize=(8, 5))
        all_heights = []

        # Plot bars
        for i, metric in enumerate(TEST_METRICS):
            row = comp_results[comp_results["metric"] == metric]
            if len(row) == 0:
                continue
            row = row.iloc[0]
            # Convert to percentages (r1/R3)
            r1 = row["mean_a"] * 100 if metric in ("r1", "R3") else row["mean_a"]
            r2 = row["mean_b"] * 100 if metric in ("r1", "R3") else row["mean_b"]
            all_heights.extend([r1, r2])

            ax.bar(i - width / 2, r1, width, label=row["model_a"] if i == 0 else "",
                   color=PRIMARY[0], alpha=0.7)
            ax.bar(i + width / 2, r2, width, label=row["model_b"] if i == 0 else "",
                   color=PRIMARY[1], alpha=0.7)

        # Adjust y-axis range
        if all_heights:
            max_h = max(all_heights)
            ax.set_ylim(0, max_h * 1.2)

        # Add significance annotations
        for i, metric in enumerate(TEST_METRICS):
            row = comp_results[comp_results["metric"] == metric]
            if len(row) == 0:
                continue
            row = row.iloc[0]
            sig = row[sig_col]
            color = "#d62728" if sig else "#7f7f7f"

            if not np.isnan(row[p_col]):
                if row[p_col] < 0.001:
                    stars = "***"
                elif row[p_col] < 0.01:
                    stars = "**"
                elif row[p_col] < 0.05:
                    stars = "*"
                else:
                    stars = "ns"
            else:
                stars = "na"

            ax.annotate(stars, xy=(i, max(r1, r2) * 1.05), ha="center", fontsize=12,
                        color=color, fontweight="bold")

        ax.set_title(f"{comp_label}: {comp['detail']}\n校正方法: {correction_method}", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(TEST_METRICS)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        # Save figure
        save_path = os.path.join(OUTPUT_DIR, f"wilcoxon_{comp_label}_{correction_method}.png")
        plt.tight_layout()
        save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
        plt.close()
        print(f"  图表已保存: {save_path}")


def generate_report(results_df):
    """Generate a statistical report with multiple correction methods."""

    def get_stars(p_val):
        """Generate significance markers from p-values."""
        if np.isnan(p_val):
            return "na"
        return "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "ns"

    lines = [
        "=" * 80,
        "Wilcoxon signed-rank test report (multiple corrections) - Section 9.4",
        "=" * 80,
        "",
        f"显著性水平: α = {ALPHA}",
        f"总检验次数: {len(results_df)} (comparison × metric)",
        "",
        "Correction methods:",
        "  - Bonferroni: single-step correction, most conservative",
        "  - Holm-Bonferroni: step-down correction with higher power",
        "  - Benjamini-Hochberg (FDR): false discovery rate control",
        "",
    ]

    # Group output by paradigm/domain
    for comp_type in ["paradigm", "domain"]:
        subset = results_df[results_df["type"] == comp_type]
        lines.append(f"\n--- {comp_type.upper()} 解耦对 ---")

        for _, row in subset.iterrows():
            # Significance markers per correction method
            bonf_stars = get_stars(row["p_bonferroni"])
            holm_stars = get_stars(row["p_holm_bonferroni"])
            bh_stars = get_stars(row["p_bh_fdr"])

            lines.extend([
                f"\n  {row['comparison']}/{row['metric']}:",
                f"    模型对比: {row['model_a']} (μ={row['mean_a']:.4f}) vs {row['model_b']} (μ={row['mean_b']:.4f})",
                f"    原始p值:   p_raw = {row['p_value']:.2e} ({'significant' if row['significant_uncorrected'] else 'not significant'})",
                f"    Bonferroni:    p = {row['p_bonferroni']:.2e} {bonf_stars} (显著: {row['significant_bonferroni']})",
                f"    Holm-Bonferroni: p = {row['p_holm_bonferroni']:.2e} {holm_stars} (显著: {row['significant_holm']})",
                f"    BH-FDR:       p = {row['p_bh_fdr']:.2e} {bh_stars} (显著: {row['significant_bh']})",
            ])

    # Summary statistics
    lines.append(f"\n--- 整体显著性汇总 ---")
    for corr_name, sig_col in [
        ("Bonferroni", "significant_bonferroni"),
        ("Holm-Bonferroni", "significant_holm"),
        ("BH-FDR", "significant_bh")
    ]:
        total_sig = results_df[sig_col].sum()
        paradigm_sig = results_df[results_df["type"] == "paradigm"][sig_col].sum()
        domain_sig = results_df[results_df["type"] == "domain"][sig_col].sum()

        lines.extend([
            f"\n  {corr_name} 校正:",
            f"    总显著数: {total_sig}/{len(results_df)}",
            f"    范式解耦显著: {paradigm_sig}/{results_df[results_df['type'] == 'paradigm'].shape[0]}",
            f"    域解耦显著: {domain_sig}/{results_df[results_df['type'] == 'domain'].shape[0]}",
        ])

    # R3 summary
    r3_results = results_df[results_df["metric"] == "R3"]
    lines.append(f"\n--- R3指标 重点汇总 ---")
    for corr_name, p_col, sig_col in [
        ("Bonferroni", "p_bonferroni", "significant_bonferroni"),
        ("Holm-Bonferroni", "p_holm_bonferroni", "significant_holm"),
        ("BH-FDR", "p_bh_fdr", "significant_bh")
    ]:
        lines.append(f"\n  {corr_name} 校正 (R3):")
        for _, row in r3_results.iterrows():
            flag = " * significant" if row[sig_col] else ""
            lines.append(f"    {row['comparison']}: p={row[p_col]:.2e}{flag}")

    # Save report
    report_path = os.path.join(OUTPUT_DIR, "wilcoxon_report_multiple_corrections.txt")
    with open(report_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))
    print(f"\n  多校正方法报告已保存: {report_path}")
    return lines


def main():
    print("=" * 60)
    print("09_Step4: Wilcoxon signed-rank test - paired model comparison")
    print("=" * 60)

    # 1. Load data
    print("\n[1/3] 加载数据...")
    df = load_data()
    print(f"  加载 {len(df)} 行 (per-dataset粒度)")
    print(f"  模型数: {df['model'].nunique()}")
    print(f"  数据集数: {df['dataset'].nunique()}")

    # 2. Run tests and multiple-comparison correction
    print(f"\n[2/3] 执行 Wilcoxon 检验 + 多重比较校正...")
    results_df = run_all_tests(df)
    results_df = apply_multiple_corrections(results_df)

    # Display core results
    print(f"\n  检验结果 ({len(results_df)} 组):")
    display_cols = [
        "comparison", "metric", "mean_a", "mean_b", "p_value",
        "p_bonferroni", "p_holm_bonferroni", "p_bh_fdr",
        "significant_bonferroni", "significant_holm", "significant_bh"
    ]
    print(results_df[display_cols].to_string(float_format=lambda x: f"{x:.2e}"))

    # 3. Save results and figures
    print("\n[3/3] 保存结果与可视化...")
    # Save CSV
    csv_path = os.path.join(OUTPUT_DIR, "wilcoxon_results_multiple_corrections.csv")
    results_df.to_csv(csv_path, index=False, encoding="utf-8-sig", float_format="%.6f")
    print(f"  结果CSV已保存: {csv_path}")

    # Generate figures for three correction methods
    for corr_method in ["bonferroni", "holm_bonferroni", "bh_fdr"]:
        print(f"\n  生成 {corr_method} 校正的可视化图...")
        plot_paired_differences(results_df, DPI, correction_method=corr_method)

    # Generate report
    generate_report(results_df)

    # Main conclusion
    print(f"\n{'=' * 60}")
    print("Main conclusions (BH-FDR correction):")
    sig_bh = results_df[results_df["significant_bh"]]
    if len(sig_bh) > 0:
        print("  Pairs remaining significant after BH-FDR correction:")
        for _, row in sig_bh.iterrows():
            print(f"    {row['comparison']}/{row['metric']}: p={row['p_bh_fdr']:.2e}")
    else:
        print("  No pairs remain significant after BH-FDR correction")

    print(f"\n[OK] 09_Step4 完成!")
    print(f"结果目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()