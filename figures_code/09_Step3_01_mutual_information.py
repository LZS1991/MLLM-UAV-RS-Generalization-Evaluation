# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
09_Step3：互信息分析：预训练范式对特征空间属性的预测力
============================================================
功能:
  计算模型属性(范式/域/架构/参数量)与特征空间指标(r1, R3, H_var, R_mean, MMD)
  之间的互信息，验证"范式影响大于域影响"的核心假说。

输入:  09_Step0 生成的 df_per_model.csv
输出:  results/09_Step3_mutual_information/
       - mutual_information_matrix.csv
       - mutual_information_heatmap.png

对应文档: 实验流程_Pretraining_Paradigm_FeatureSpace.md §9.3
"""

from result_saver import save_both
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mutual_info_score
from sklearn.preprocessing import KBinsDiscretizer

# Matplotlib font settings
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------- Path configuration ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

try:
    from utils.config import Config, get_cmap, PRIMARY
    config = Config()
    RESULT_DIR = getattr(config, 'RESULT_DIR', './')
    DPI = getattr(config, 'DPI', 300)
except Exception:
    RESULT_DIR = './'
    DPI = 300
    PRIMARY = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    get_cmap = lambda name: "RdBu_r" if name == "diverging" else "Blues"  # noqa: E731

STEP0_DIR = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation")
OUTPUT_DIR = os.path.join(RESULT_DIR, "results", "09_Step3_mutual_information")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Configuration ----------
FEATURE_COLS = ["paradigm", "domain", ]  # 模型属性
TARGET_COLS = ["r1_mean", "R3_mean", "H_var_mean", "R_mean_mean", "MMD_mean"]  # 特征空间指标
N_BINS = 5  # 连续变量离散化bin数
RANDOM_SEED = 42


def load_data():
    """Load df_per_model."""
    path = os.path.join(STEP0_DIR, "feature_space_metrics_summary_per_model.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"未找到 {path}，请先运行 09_Step0_general_data_preparation.py"
        )
    return pd.read_csv(path, encoding="utf-8-sig")


def compute_mutual_information(df, feature_cols, target_cols, n_bins=N_BINS):
    """
    计算模型属性对特征空间指标的互信息.

    I(X; Y) = ΣΣ p(x,y) log(p(x,y) / (p(x)p(y)))

    Args:
        df: DataFrame (26行, 模型级聚合)
        feature_cols: 模型属性列名列表
        target_cols: 特征空间指标列名列表
        n_bins: 连续变量离散化bin数

    Returns:
        mi_matrix: DataFrame, shape (len(feature_cols), len(target_cols))
    """
    mi_matrix = pd.DataFrame(index=feature_cols, columns=target_cols, dtype=float)

    discretizer = KBinsDiscretizer(n_bins=n_bins, encode='ordinal', strategy='quantile', quantile_method='averaged_inverted_cdf')
    rng = np.random.RandomState(RANDOM_SEED)

    for feat_col in feature_cols:
        for target_col in target_cols:
            # Get valid data pairs
            valid_mask = df[feat_col].notna() & df[target_col].notna()
            if valid_mask.sum() < 10:
                print(f"  [警告] {feat_col} vs {target_col}: 有效数据过少 ({valid_mask.sum()})")
                mi_matrix.loc[feat_col, target_col] = np.nan
                continue

            X = df.loc[valid_mask, feat_col].values
            Y = df.loc[valid_mask, target_col].values

            # Discretize continuous variables
            if df[feat_col].dtype in ['float64', 'int64', 'float32', 'int32']:
                X_disc = discretizer.fit_transform(X.reshape(-1, 1)).flatten().astype(int)
            else:
                X_disc = pd.Categorical(df.loc[valid_mask, feat_col]).codes

            Y_disc = discretizer.fit_transform(Y.reshape(-1, 1)).flatten().astype(int)

            # Compute mutual information
            mi = mutual_info_score(X_disc, Y_disc)
            mi_matrix.loc[feat_col, target_col] = mi

    return mi_matrix


def plot_mi_heatmap(mi_matrix, dpi=600):
    """Plot the mutual-information heatmap."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Annotate values
    annot = mi_matrix.copy().astype(float)
    annot_fmt = annot.map(lambda x: f"{x:.4f}" if pd.notna(x) else "NaN")

    sns.heatmap(
        mi_matrix.astype(float),
        annot=annot_fmt.values,
        fmt="",
        cmap=get_cmap("sequential_pos"),
        vmin=0,
        vmax=mi_matrix.max().max(),
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Mutual Information (nats)", "shrink": 0.8},
        ax=ax,
    )

    ax.set_title("Mutual Information: Model Attributes vs Feature Space Metrics (n=26)",
                 fontsize=13, pad=15)
    ax.set_xlabel("Feature Space Metrics", fontsize=11)
    ax.set_ylabel("Model Attributes", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, "mutual_information_heatmap.png")
    save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  热力图已保存: {save_path}")


def generate_interpretation(mi_matrix):
    """Generate mutual-information interpretation."""
    lines = [
        "=" * 60,
        "Mutual-information interpretation (Section 9.3)",
        "=" * 60,
    ]

    # Find the strongest predictor for each target
    for target in mi_matrix.columns:
        max_feat = mi_matrix[target].idxmax()
        max_mi = mi_matrix.loc[max_feat, target]
        lines.append(f"\n【{target}】最强预测因子: {max_feat} (MI={max_mi:.4f})")

        # Sort all features
        sorted_feats = mi_matrix[target].sort_values(ascending=False)
        lines.append("  Attribute importance ranking:")
        for feat, mi in sorted_feats.items():
            bar = "█" * int(mi * 20)
            lines.append(f"    {feat:>15s}: {mi:.4f} {bar}")

    # Core check: paradigm vs. domain
    lines.append("\n" + "-" * 60)
    lines.append("Core check: paradigm vs. domain predictive power")
    lines.append("-" * 60)

    paradigm_mi = mi_matrix.loc["paradigm"]
    domain_mi = mi_matrix.loc["domain"]

    for target in mi_matrix.columns:
        p_mi = paradigm_mi[target]
        d_mi = domain_mi[target]
        winner = "paradigm" if p_mi > d_mi else "domain" if d_mi > p_mi else "tie"
        lines.append(f"  {target:>15s}: 范式MI={p_mi:.4f}, 域MI={d_mi:.4f} → {winner}更强")

    # Count wins and losses
    paradigm_wins = (paradigm_mi > domain_mi).sum()
    domain_wins = (domain_mi > paradigm_mi).sum()
    lines.append(f"\n统计: 范式更优 {paradigm_wins} 个指标, 域更优 {domain_wins} 个指标")

    if paradigm_wins > domain_wins:
        lines.append("\n★ 结论: 支持'范式影响大于域影响'假说")
    else:
        lines.append("\n✗ 结论: 不支持假说, 需进一步分析")

    report_path = os.path.join(OUTPUT_DIR, "mutual_information_report.txt")
    with open(report_path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines))
    print(f"\n  报告已保存: {report_path}")
    return lines


def plot_bar_comparison(mi_matrix, dpi=600):
    """Plot the paradigm-vs-domain MI comparison bars."""
    fig, ax = plt.subplots(figsize=(12, 5))

    x = np.arange(len(mi_matrix.columns))
    width = 0.35

    paradigm_vals = mi_matrix.loc["paradigm"].values
    domain_vals = mi_matrix.loc["domain"].values

    bars1 = ax.bar(x - width/2, paradigm_vals, width, label="paradigm", color=PRIMARY[0], alpha=0.8)
    bars2 = ax.bar(x + width/2, domain_vals, width, label="domain", color=PRIMARY[1], alpha=0.8)

    ax.set_xlabel("Feature Space Metric", fontsize=12)
    ax.set_ylabel("Mutual Information (nats)", fontsize=12)
    ax.set_title("Paradigm vs Domain: Predictive Power Comparison", fontsize=14, pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(mi_matrix.columns, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Value labels
    for bar in bars1:
        height = bar.get_height()
        if not np.isnan(height):
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        if not np.isnan(height):
            ax.annotate(f'{height:.3f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "paradigm_vs_domain_comparison.png")
    save_both(plt, save_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"  对比柱状图已保存: {save_path}")


def main():
    print("=" * 60)
    print("09_Step3: mutual information - predictive power of pretraining paradigm")
    print("=" * 60)

    # 1. Load data
    print("\n[1/4] 加载数据...")
    df = load_data()
    print(f"  加载 {len(df)} 个模型")
    print(f"  特征列: {FEATURE_COLS}")
    print(f"  目标列: {TARGET_COLS}")

    # Check that columns exist
    missing_features = [c for c in FEATURE_COLS if c not in df.columns]
    missing_targets = [c for c in TARGET_COLS if c not in df.columns]
    if missing_features:
        raise ValueError(f"缺少特征列: {missing_features}")
    if missing_targets:
        raise ValueError(f"缺少目标列: {missing_targets}")

    # 2. Compute mutual information
    print("\n[2/4] 计算互信息矩阵...")
    mi_matrix = compute_mutual_information(df, FEATURE_COLS, TARGET_COLS, N_BINS)
    print(f"  矩阵形状: {mi_matrix.shape}")
    print(mi_matrix)

    # 3. Save results
    print("\n[3/4] 保存结果...")
    csv_path = os.path.join(OUTPUT_DIR, "mutual_information_matrix.csv")
    mi_matrix.to_csv(csv_path, encoding="utf-8-sig", float_format="%.6f")
    print(f"  CSV已保存: {csv_path}")

    # 4. Visualize and interpret
    print("\n[4/4] 可视化与解读...")
    plot_mi_heatmap(mi_matrix, DPI)
    plot_bar_comparison(mi_matrix, DPI)
    report = generate_interpretation(mi_matrix)
    print("\n".join(report[:30]))  # 打印部分报告

    print(f"\n{'=' * 60}")
    print("Done: 09_Step3.")
    print(f"📁 结果目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()