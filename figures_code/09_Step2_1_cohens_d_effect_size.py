# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
09_Step2：Cohen's d 效应量：范式间差异的实践显著性
========================================================
功能:
  计算3组范式配对 (SS-Disc vs MIM, SS-Disc vs Supervised, MIM vs Supervised)
  在4个PCA指标 (r1, R3, H_var, R_mean) 上的Cohen's d及Bootstrap置信区间

输入:  09_Step0 生成的 df_per_dataset.csv
输出:  results/09_Step2_Cohens_d_effect_size/
       - cohens_d_results.csv         (Cohen's d + 95% CI 汇总表)
       - cohens_d_forest_plot.png     (森林图)
       - cohens_d_boxplot.png         (分组箱线图)

对应文档: 实验流程_Pretraining_Paradigm_FeatureSpace.md §9.2
"""

from result_saver import save_both
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Matplotlib font settings
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- Path configuration ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

try:
    from utils.config import Config

    config = Config()
    RESULT_DIR = getattr(config, 'RESULT_DIR', './')
    DPI = getattr(config, 'DPI', 300)
except ImportError:
    RESULT_DIR = './'
    DPI = 300

STEP0_DIR = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation")
OUTPUT_DIR = os.path.join(RESULT_DIR, "results", "09_Step2_1_Cohens_d_effect_size")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Paradigm definitions (match the CSV paradigm column) ----------
PARADIGM_NAMES = {
    "SS-Discriminative": "SS-Disc",
    "MIM": "MIM",
    "Supervised": "Supervised",
}
# Three pairs (string paradigm names, matching the CSV paradigm column)
PARADIGM_PAIRS = [
    ("SS-Discriminative", "MIM", "SS-Disc vs MIM"),
    ("SS-Discriminative", "Supervised", "SS-Disc vs Supervised"),
    ("MIM", "Supervised", "MIM vs Supervised"),
]
# Four metrics
METRICS = ["r1", "R3", "H_var", "R_mean"]

# ---------- Bootstrap random seed ----------
RANDOM_SEED = 42


def load_data():
    """Load df_per_dataset."""
    # Load from Step0 output, fall back to project root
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


def cohens_d(group_a, group_b):
    """
    计算Cohen's d:
    d = (μ_A - μ_B) / s_pooled
    s_pooled = sqrt(((n_A-1)*s_A² + (n_B-1)*s_B²) / (n_A + n_B - 2))
    """
    n_a, n_b = len(group_a), len(group_b)
    mean_a, mean_b = np.mean(group_a), np.mean(group_b)
    var_a, var_b = np.var(group_a, ddof=1), np.var(group_b, ddof=1)

    s_pooled = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    d = (mean_a - mean_b) / s_pooled
    return d


def cohens_d_with_bootstrap(group_a, group_b, n_bootstrap=1000, ci=0.95):
    """
    Compute Cohen's d with a bootstrap confidence interval.

    Returns:
        d: Cohen's d effect size.
        ci_lower, ci_upper: bootstrap confidence interval.
        bootstrap_ds: bootstrap replicates.
    """
    n_a, n_b = len(group_a), len(group_b)
    d = cohens_d(group_a, group_b)

    rng = np.random.RandomState(RANDOM_SEED)
    bootstrap_ds = []
    for _ in range(n_bootstrap):
        sample_a = rng.choice(group_a, size=n_a, replace=True)
        sample_b = rng.choice(group_b, size=n_b, replace=True)
        bootstrap_ds.append(cohens_d(sample_a, sample_b))
    bootstrap_ds = np.array(bootstrap_ds)

    alpha = 1 - ci
    ci_lower = np.percentile(bootstrap_ds, alpha / 2 * 100)
    ci_upper = np.percentile(bootstrap_ds, (1 - alpha / 2) * 100)

    return d, ci_lower, ci_upper, bootstrap_ds


def interpret_d(d):
    """Interpret a Cohen's d value."""
    d_abs = abs(d)
    if d_abs < 0.2:
        return "negligible"
    elif d_abs < 0.5:
        return "small"
    elif d_abs < 0.8:
        return "medium"
    else:
        return "large"


def compute_all_cohens_d(df):
    """
    Compute Cohen's d for all paradigm pairs and all metrics.
    """
    results = []
    for paradigm_a, paradigm_b, pair_label in PARADIGM_PAIRS:
        for metric in METRICS:
            group_a = df[df["paradigm"] == paradigm_a][metric].dropna().values
            group_b = df[df["paradigm"] == paradigm_b][metric].dropna().values

            if len(group_a) < 5 or len(group_b) < 5:
                print(f"  [跳过] {pair_label}/{metric}: 样本量不足 (n_a={len(group_a)}, n_b={len(group_b)})")
                continue

            d, ci_lower, ci_upper, bootstrap_ds = cohens_d_with_bootstrap(group_a, group_b)

            direction = f"{PARADIGM_NAMES.get(paradigm_a, paradigm_a)} > {PARADIGM_NAMES.get(paradigm_b, paradigm_b)}"
            if d < 0:
                direction = f"{PARADIGM_NAMES.get(paradigm_b, paradigm_b)} > {PARADIGM_NAMES.get(paradigm_a, paradigm_a)}"

            results.append({
                "pair": pair_label,
                "metric": metric,
                "paradigm_a": PARADIGM_NAMES.get(paradigm_a, paradigm_a),
                "paradigm_b": PARADIGM_NAMES.get(paradigm_b, paradigm_b),
                "n_a": len(group_a),
                "n_b": len(group_b),
                "mean_a": round(np.mean(group_a), 6),
                "mean_b": round(np.mean(group_b), 6),
                "std_a": round(np.std(group_a, ddof=1), 6),
                "std_b": round(np.std(group_b, ddof=1), 6),
                "cohens_d": round(d, 4),
                "ci_lower": round(ci_lower, 4),
                "ci_upper": round(ci_upper, 4),
                "direction": direction,
                "interpretation": interpret_d(d),
            })
    return pd.DataFrame(results)


def plot_forest(results_df, dpi=600):
    """Plot the Cohen's d forest chart."""
    n_results = len(results_df)
    fig, ax = plt.subplots(figsize=(10, 0.5 * n_results + 2))

    y_positions = range(n_results)
    colors = {"large": "#d62728", "medium": "#ff7f0e", "small": "#2ca02c", "negligible": "#1f77b4"}

    for i, (_, row) in enumerate(results_df.iterrows()):
        d = row["cohens_d"]
        ci_l = row["ci_lower"]
        ci_u = row["ci_upper"]
        color = colors.get(row["interpretation"], "#1f77b4")

        ax.errorbar(d, i, xerr=[[d - ci_l], [ci_u - d]],
                    fmt="o", color=color, capsize=3, markersize=6, elinewidth=2)

    # Zero line
    ax.axvline(x=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.5)

    # Labels
    labels = [f"{r['pair']}: {r['metric']}" for _, r in results_df.iterrows()]
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Cohen's d", fontsize=12)
    ax.set_title("Cohen's d Effect Size (with 95% Bootstrap CI)", fontsize=14, pad=15)

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=colors["large"], label="|d| ≥ 0.8 (large)"),
        Patch(facecolor=colors["medium"], label="0.5 ≤ |d| < 0.8 (medium)"),
        Patch(facecolor=colors["small"], label="0.2 ≤ |d| < 0.5 (small)"),
        Patch(facecolor=colors["negligible"], label="|d| < 0.2 (negligible)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "cohens_d_forest_plot.png")
    save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  森林图已保存: {save_path}")


def plot_boxplot(df, dpi=600):
    """Plot paradigm-grouped boxplots (R3 shown)."""
    # Compute sample count per paradigm
    paradigm_order = ["SS-Discriminative", "MIM", "Supervised"]
    paradigm_short = {"SS-Discriminative": "SS-Disc", "MIM": "MIM", "Supervised": "Supervised"}
    paradigm_labels = {}
    for p in paradigm_order:
        n = len(df[df["paradigm"] == p])
        n_models = df[df["paradigm"] == p]["model"].nunique()
        paradigm_labels[p] = f"{paradigm_short[p]}\n(n={n_models}×{df['dataset'].nunique()})"

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, metric in zip(axes.flat, METRICS):
        data_groups = []
        labels = []
        for p_name in paradigm_order:
            vals = df[df["paradigm"] == p_name][metric].dropna().values
            if len(vals) > 0:
                data_groups.append(vals)
                labels.append(paradigm_labels.get(p_name, str(p_name)))

        bp = ax.boxplot(
            data_groups,
            tick_labels=labels,
            patch_artist=True,
            widths=0.5,
            # showfliers=False,  # hide outliers
            flierprops={  # 异常值样式配置
                'marker': 'o',
                'markersize': 3,  # 缩小点的大小
                'alpha': 0.5,  # 增加透明度
                'markeredgecolor': 'gray',  # 边框颜色
                'markerfacecolor': 'gray'  # 填充颜色
            }
        )
        colors_box = ["#1f77b4", "#ff7f0e", "#2ca02c"]
        for patch, color in zip(bp["boxes"], colors_box[:len(data_groups)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.5)

        ax.set_title(f"Paradigm Comparison: {metric}", fontsize=12)
        ax.set_ylabel(metric)
        ax.grid(axis="y", alpha=0.3)

    plt.suptitle("PCA Metrics by Pretraining Paradigm (per-dataset observations)",
                 fontsize=14, y=1.01)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "cohens_d_boxplot.png")
    save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  箱线图已保存: {save_path}")


def main():
    print("=" * 60)
    print("09_Step2: Cohen's d effect size analysis")
    print("=" * 60)

    df = load_data()
    print(f"\n  加载数据: {df.shape}")
    print(f"  范式分布: {df['paradigm'].value_counts().to_dict()}")
    print(f"  数据集数: {df['dataset'].nunique()}")
    print(f"  模型数: {df['model'].nunique()}")

    results_df = compute_all_cohens_d(df)
    print(f"\n  Cohen's d 结果 ({len(results_df)} 组):")
    print(results_df[["pair", "metric", "cohens_d", "ci_lower", "ci_upper", "interpretation"]].to_string())

    # Save CSV
    csv_path = os.path.join(OUTPUT_DIR, "cohens_d_results.csv")
    results_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n  CSV已保存: {csv_path}")

    # Visualization
    plot_forest(results_df, DPI)
    plot_boxplot(df, DPI)

    # Key summary
    print(f"\n{'=' * 60}")
    print("Key observations:")
    large_effects = results_df[results_df["interpretation"] == "large"]
    if len(large_effects) > 0:
        for _, row in large_effects.iterrows():
            print(f"  >> {row['pair']} / {row['metric']}: d={row['cohens_d']:.3f} "
                  f"[{row['ci_lower']:.3f}, {row['ci_upper']:.3f}] -> large effect")

    # Focus on R3
    r3_results = results_df[results_df["metric"] == "R3"]
    print("\n  R3指标汇总:")
    for _, row in r3_results.iterrows():
        flag = " [supports the main hypothesis]" if row["interpretation"] == "large" else ""
        print(f"    {row['pair']}: d={row['cohens_d']:.3f} [{row['ci_lower']:.3f}, {row['ci_upper']:.3f}]"
              f" ({row['interpretation']}){flag}")

    print(f"\n[OK] 09_Step2 完成!")
    print(f"结果目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
