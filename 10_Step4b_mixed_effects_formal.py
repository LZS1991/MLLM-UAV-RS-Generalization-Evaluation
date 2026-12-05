#!/usr/bin/env python3
"""
Mixed-Effects 模型完整可审计报告
=================================================================
问题: 核心结论依赖 ICC=82--90%、domain=51--63%、paradigm=4--32%，
      但主文未给出响应变量、固定效应设计矩阵、参考水平、交互项、
      随机效应层级、估计方法和 CI。

分析内容:
1. 明确报告完整模型公式: Y ~ paradigm + domain + paradigm:domain + (1 | model_family)
2. 报告方差分量表 (随机截距、残差、ICC)
3. 报告固定效应系数表 (含 CI 和 p 值)
4. 使用 model-family 而非 model-identity 作为随机效应层级
5. 报告 conditional vs marginal R²
6. 报告替代模型敏感性 (leave-one-family-out)
7. 明确区分 model identity / model family / architecture 层级

输入: results/10_step1_sep_spectral_analysis/ 或其他已有 PCA 结果 CSV
输出: results/10_Step4b_Mixed_Effects_Formal/
      - mixed_effects_full_model.json   (完整模型输出)
      - mixed_effects_variance_components.csv
      - mixed_effects_fixed_effects.csv
      - mixed_effects_sensitivity.csv  (留一族的敏感性)

依赖: pip install statsmodels pymer4

说明: 混合效应模型审计脚本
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
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.saver import save_json, save_csv
from utils.config import Config


# ============================================================
# 模型族 (model family) 层级定义
# ============================================================
MODEL_FAMILY_MAP = {
    # DINOv3 family
    "DINOv3-ViT-Base-lvd1689m": "DINOv3",
    "DINOv3-ViT-Large-lvd1689m": "DINOv3",
    "DINOv3-ViT-Large-sat493m": "DINOv3",
    # MAE family
    "facebook-vit-mae-base": "MAE",
    "facebook-vit-mae-large": "MAE",
    # BEiT family
    "microsoft-beit-base": "BEiT",
    "microsoft-beit-large": "BEiT",
    # ViT family (supervised)
    "google-vit-base": "ViT",
    "google-vit-large": "ViT",
    # DeiT3 family
    "timm-deit3_base": "DeiT3",
    "timm-deit3_large": "DeiT3",
    # EVA02 family
    "timm-eva02-base": "EVA02",
    "timm-eva02-large": "EVA02",
    # ConvNeXt family
    "facebook-convnext-base": "ConvNeXt",
    "facebook-convnext-large": "ConvNeXt",
    # SwinV2 family
    "microsoft-swinv2-base": "SwinV2",
    "microsoft-swinv2-large": "SwinV2",
    # Sentinel2 family
    "Sentinel2_SwinB_MI_RGB": "Sentinel2",
    "Sentinel2_SwinB_SI_RGB": "Sentinel2",
    # Aerial family
    "Aerial_SwinB_MI": "Aerial",
    "Aerial_SwinB_SI": "Aerial",
    # SelectiveMAE family
    "SelectiveMAE-ViT-Base-4M": "SelectiveMAE",
    "SelectiveMAE-ViT-Base-13M": "SelectiveMAE",
    "SelectiveMAE-ViT-Large-4M": "SelectiveMAE",
    "SelectiveMAE-ViT-Large-13M": "SelectiveMAE",
    # RSP family
    "RSP-RN-50": "RSP",
    "RSP-Swin-T": "RSP",
    "RSP-VitAEv2-S": "RSP",
    # MTP family
    "MTP_ViT_B_RVSA": "MTP",
    "MTP_ViT_L_RVSA": "MTP",
    # Individual models (N=1 groups)
    "GFM_SwinB": "GFM",
    "SatMAEPP_rgb": "SatMAEPP",
}

# 架构层级
ARCHITECTURE_MAP = {
    "DINOv3-ViT-Base-lvd1689m": "ViT-B",
    "DINOv3-ViT-Large-lvd1689m": "ViT-L",
    "DINOv3-ViT-Large-sat493m": "ViT-L",
    "facebook-vit-mae-base": "ViT-B",
    "facebook-vit-mae-large": "ViT-L",
    "microsoft-beit-base": "ViT-B",
    "microsoft-beit-large": "ViT-L",
    "google-vit-base": "ViT-B",
    "google-vit-large": "ViT-L",
    "timm-deit3_base": "ViT-B",
    "timm-deit3_large": "ViT-L",
    "timm-eva02-base": "ViT-B",
    "timm-eva02-large": "ViT-L",
    "SelectiveMAE-ViT-Base-4M": "ViT-B",
    "SelectiveMAE-ViT-Base-13M": "ViT-B",
    "SelectiveMAE-ViT-Large-4M": "ViT-L",
    "SelectiveMAE-ViT-Large-13M": "ViT-L",
    "MTP_ViT_B_RVSA": "ViT-B-RVSA",
    "MTP_ViT_L_RVSA": "ViT-L-RVSA",
    "SatMAEPP_rgb": "ViT-L",
    "Sentinel2_SwinB_MI_RGB": "Swin-B",
    "Sentinel2_SwinB_SI_RGB": "Swin-B",
    "Aerial_SwinB_MI": "Swin-B",
    "Aerial_SwinB_SI": "Swin-B",
    "GFM_SwinB": "Swin-B",
    "microsoft-swinv2-base": "SwinV2-B",
    "microsoft-swinv2-large": "SwinV2-L",
    "RSP-Swin-T": "Swin-T",
    "facebook-convnext-base": "ConvNeXt-B",
    "facebook-convnext-large": "ConvNeXt-L",
    "RSP-RN-50": "ResNet-50",
    "RSP-VitAEv2-S": "ViTAEv2-S",
}


def load_pca_results_csv(pca_csv_path: str) -> pd.DataFrame:
    """
    从现有 PCA 分析结果 CSV 加载数据。
    预期列: model, dataset, r_1, R_3, H_var, R_mean, Frechet_distance
    """
    df = pd.read_csv(pca_csv_path)
    print(f"  Loaded {len(df)} rows from {pca_csv_path}")
    print(f"  Columns: {list(df.columns)}")
    return df


def build_mixed_effects_data(df: pd.DataFrame, response_col: str) -> pd.DataFrame:
    """
    构建 mixed-effects 分析所需的结构化数据。

    添加列:
    - model_family: 模型族 (随机截距层级)
    - architecture: 架构类型
    - paradigm: 预训练范式
    - domain: 预训练域
    """
    df = df.copy()
    df["model_family"] = df["model"].map(MODEL_FAMILY_MAP).fillna("Unknown")
    df["architecture"] = df["model"].map(ARCHITECTURE_MAP).fillna("Unknown")
    df["paradigm"] = df["model"].map(
        lambda m: Config.VFM_MODELS.get(m, {}).get("paradigm", "Unknown")
    ).fillna("Unknown")
    df["domain"] = df["model"].map(
        lambda m: Config.VFM_MODELS.get(m, {}).get("domain", "Unknown")
    ).fillna("Unknown")

    # 排除 N=1 的 family（无法估计随机效应方差）
    family_counts = df.drop_duplicates("model")["model_family"].value_counts()
    valid_families = family_counts[family_counts >= 2].index
    df = df[df["model_family"].isin(valid_families)].copy()

    return df


def fit_random_intercept_model(df: pd.DataFrame, response_col: str,
                                fixed_effects: List[str],
                                random_effect: str = "model_family") -> Dict:
    """
    拟合随机截距 mixed-effects 模型。

    Y_ij = β_0 + Σβ_k * X_k + u_j + ε_ij
    其中 u_j ~ N(0, σ²_u), ε_ij ~ N(0, σ²_e)

    Returns
    -------
    dict with:
    - variance_components: {sigma_u, sigma_e, ICC, conditional_R2, marginal_R2}
    - fixed_effects: [{term, coef, se, t, p, ci_lower, ci_upper}]
    - model_formula: str
    - n_groups, n_obs
    """
    import statsmodels.api as sm
    from statsmodels.regression.mixed_linear_model import MixedLM

    # 构建公式
    fe_formula = " + ".join(fixed_effects)
    formula = f"{response_col} ~ {fe_formula}"

    # 准备数据
    groups = df[random_effect].values
    exog_cols = fixed_effects

    # One-hot encode categorical fixed effects
    exog_df = pd.get_dummies(df[exog_cols], drop_first=True)
    exog = sm.add_constant(exog_df.astype(float))

    endog = df[response_col].values.astype(float)

    # Fit model
    model = MixedLM(endog, exog, groups=groups, exog_re=None)
    result = model.fit(reml=True, method=["lbfgs"])

    # 提取方差分量
    sigma_u_sq = result.cov_re.iloc[0, 0]  # 随机截距方差
    sigma_e_sq = result.scale  # 残差方差
    ICC = sigma_u_sq / (sigma_u_sq + sigma_e_sq)

    # 提取固定效应
    fixed_effects_table = []
    for i, term in enumerate(exog.columns):
        coef = result.fe_params.iloc[i]
        se = result.bse_fe.iloc[i]
        t_val = coef / se if se > 0 else 0
        # 使用正态近似计算 p 值
        p_val = 2 * (1 - stats.norm.cdf(abs(t_val)))
        ci_lower = coef - 1.96 * se
        ci_upper = coef + 1.96 * se

        fixed_effects_table.append({
            "term": term,
            "coefficient": float(coef),
            "std_error": float(se),
            "t_value": float(t_val),
            "p_value": float(p_val),
            "ci_95_lower": float(ci_lower),
            "ci_95_upper": float(ci_upper),
        })

    # 计算条件 R² (Nakagawa et al.)
    # R²_conditional = (σ²_f + σ²_u) / (σ²_f + σ²_u + σ²_e)
    var_fixed = np.var(np.dot(exog.values, result.fe_params.values))
    R2_conditional = (var_fixed + sigma_u_sq) / (var_fixed + sigma_u_sq + sigma_e_sq)
    R2_marginal = var_fixed / (var_fixed + sigma_u_sq + sigma_e_sq)

    return {
        "model_formula": formula,
        "n_groups": int(len(set(groups))),
        "n_obs": int(result.nobs),
        "converged": result.converged,
        "variance_components": {
            "sigma_u_sq_random_intercept": float(sigma_u_sq),
            "sigma_e_sq_residual": float(sigma_e_sq),
            "ICC": float(ICC),
            "R2_conditional": float(R2_conditional),
            "R2_marginal": float(R2_marginal),
            "log_likelihood": float(result.llf),
            "AIC": float(result.aic),
        },
        "fixed_effects": fixed_effects_table,
        "random_effect": random_effect,
        "response": response_col,
    }


def compute_variance_partition_ANOVA(df: pd.DataFrame, response_col: str):
    """
    使用分层 ANOVA 分解方差（补充 mixed-effects）：
    Y ~ model_family + paradigm:domain + dataset + residual
    报告平方和占比（非因果，仅为描述性分解）。
    """
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    # 构建 ANOVA 模型
    formula = f"{response_col} ~ C(model_family) + C(paradigm) + C(domain) + C(dataset) + C(paradigm):C(domain)"
    model = ols(formula, data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)

    # 计算方差占比
    total_ss = anova_table["sum_sq"].sum()
    partition = {}
    for term in anova_table.index:
        partition[term] = {
            "SS": float(anova_table.loc[term, "sum_sq"]),
            "df": int(anova_table.loc[term, "df"]),
            "F": float(anova_table.loc[term, "F"]),
            "p": float(anova_table.loc[term, "PR(>F)"]),
            "variance_pct": float(anova_table.loc[term, "sum_sq"] / total_ss * 100),
        }

    return partition, anova_table


def leave_one_family_out(df: pd.DataFrame, response_col: str,
                          fixed_effects: List[str]) -> pd.DataFrame:
    """
    留一族敏感性分析 (leave-one-family-out)。

    每次排除一个 model family，重新拟合 mixed-effects 模型，
    观察方差分量估计的稳定性。
    """
    families = df["model_family"].unique()
    sensitivity_rows = []

    for held_out in families:
        df_subset = df[df["model_family"] != held_out].copy()
        if df_subset["model_family"].nunique() < 2:
            continue  # 至少需要2个family

        try:
            result = fit_random_intercept_model(df_subset, response_col, fixed_effects)
            sensitivity_rows.append({
                "held_out_family": held_out,
                "n_groups": result["n_groups"],
                "n_obs": result["n_obs"],
                "ICC": result["variance_components"]["ICC"],
                "R2_conditional": result["variance_components"]["R2_conditional"],
                "R2_marginal": result["variance_components"]["R2_marginal"],
                "sigma_u": np.sqrt(result["variance_components"]["sigma_u_sq_random_intercept"]),
                "sigma_e": np.sqrt(result["variance_components"]["sigma_e_sq_residual"]),
                "converged": result["converged"],
            })
        except Exception as e:
            print(f"  ⚠ Leave-out {held_out}: fit failed ({e})")
            sensitivity_rows.append({
                "held_out_family": held_out,
                "n_groups": df_subset["model_family"].nunique(),
                "n_obs": len(df_subset),
                "ICC": None,
                "converged": False,
                "error": str(e),
            })

    return pd.DataFrame(sensitivity_rows)


def main():
    parser = argparse.ArgumentParser(description="Mixed-Effects Formal Reporting")

    config = Config()
    RESULT_DIR = getattr(config, 'RESULT_DIR', './')
    df_per_model_path = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation", "feature_space_metrics_summary_per_model.csv")
    parser.add_argument("--pca_csv", type=str, default=df_per_model_path,
                        help="Path to existing PCA results CSV (with model, dataset, r_1, R_3, H_var columns)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--response_vars", type=str, nargs="+",
                        default=["r1", "R3", "H_var"],
                        help="Response variables to analyze (default: r1 R3 H_var matching per-dataset CSV columns)")
    args = parser.parse_args()

    config = Config()
    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Step4b_Mixed_Effects_Formal"
    )
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    print(f"\n{'='*60}")
    print("Mixed-Effects Formal Reporting (P0-7)")
    print(f"{'='*60}")

    df = load_pca_results_csv(args.pca_csv)

    all_models_results = {}

    for response_col in args.response_vars:
        if response_col not in df.columns:
            print(f"  ⚠ Column '{response_col}' not found in data, skip")
            continue

        print(f"\n{'='*40}")
        print(f"  Response: {response_col}")
        print(f"{'='*40}")

        # 构建 mixed-effects 数据
        df_me = build_mixed_effects_data(df, response_col)
        print(f"  Valid rows: {len(df_me)}, Families: {df_me['model_family'].nunique()}")

        # 拟合模型
        fixed_effects = ["paradigm", "domain", "dataset"]
        # 只保留在数据中的列
        fixed_effects = [c for c in fixed_effects if c in df_me.columns and df_me[c].nunique() > 1]

        print(f"\n  Fitting mixed-effects model...")
        me_result = fit_random_intercept_model(df_me, response_col, fixed_effects)

        # 打印方差分量
        vc = me_result["variance_components"]
        print(f"\n  Variance Components:")
        print(f"    σ²_u (family random intercept): {vc['sigma_u_sq_random_intercept']:.6f}")
        print(f"    σ²_e (residual): {vc['sigma_e_sq_residual']:.6f}")
        print(f"    ICC: {vc['ICC']:.4f} ({vc['ICC']*100:.1f}%)")
        print(f"    R²_conditional: {vc['R2_conditional']:.4f}")
        print(f"    R²_marginal: {vc['R2_marginal']:.4f}")

        # 打印固定效应
        print(f"\n  Fixed Effects (top significant):")
        fe_sorted = sorted(me_result["fixed_effects"],
                           key=lambda x: abs(x["coefficient"]), reverse=True)
        for fe in fe_sorted[:8]:
            sig = "***" if fe["p_value"] < 0.001 else "**" if fe["p_value"] < 0.01 else "*" if fe["p_value"] < 0.05 else ""
            print(f"    {fe['term']:30s} β={fe['coefficient']:8.4f}  SE={fe['std_error']:8.4f}  p={fe['p_value']:.4f} {sig}")

        # ANOVA 方差分解
        print(f"\n  ANOVA Variance Partition:")
        vp, anova_table = compute_variance_partition_ANOVA(df_me, response_col)
        for term, info in sorted(vp.items(), key=lambda x: x[1]["SS"], reverse=True):
            print(f"    {term:40s} SS={info['SS']:10.2f}  {info['variance_pct']:5.1f}%  p={info['p']:.4f}")

        # 留一族敏感性
        print(f"\n  Leave-One-Family-Out Sensitivity...")
        sensitivity_df = leave_one_family_out(df_me, response_col, fixed_effects)
        print(f"    ICC range: [{sensitivity_df['ICC'].min():.4f}, {sensitivity_df['ICC'].max():.4f}]")
        print(f"    ICC CV: {sensitivity_df['ICC'].std() / sensitivity_df['ICC'].mean():.4f}")

        all_models_results[response_col] = {
            "mixed_effects": me_result,
            "anova_partition": vp,
            "sensitivity": sensitivity_df.to_dict("records"),
        }

        # 保存单个响应变量的结果
        resp_dir = os.path.join(output_dir, response_col)
        os.makedirs(resp_dir, exist_ok=True)
        save_json(me_result, os.path.join(resp_dir, "mixed_effects_model.json"))
        variance_csv_path = os.path.join(resp_dir, "variance_components.csv")
        pd.DataFrame([me_result["variance_components"]]).to_csv(
            variance_csv_path, index=False, float_format="%.6f"
        )
        fe_csv_path = os.path.join(resp_dir, "fixed_effects.csv")
        pd.DataFrame(me_result["fixed_effects"]).to_csv(
            fe_csv_path, index=False, float_format="%.6f"
        )
        save_csv(sensitivity_df, os.path.join(resp_dir, "leave_one_family_out_sensitivity.csv"))

    # 保存全部结果
    save_json(all_models_results, os.path.join(output_dir, "all_models_results.json"))

    # 生成汇总表
    summary_rows = []
    for resp, data in all_models_results.items():
        vc = data["mixed_effects"]["variance_components"]
        summary_rows.append({
            "response": resp,
            "ICC": f"{vc['ICC']:.4f}",
            "ICC_pct": f"{vc['ICC']*100:.1f}%",
            "R2_conditional": f"{vc['R2_conditional']:.4f}",
            "R2_marginal": f"{vc['R2_marginal']:.4f}",
            "n_groups": data["mixed_effects"]["n_groups"],
            "n_obs": data["mixed_effects"]["n_obs"],
            "converged": data["mixed_effects"]["converged"],
        })

    summary_df = pd.DataFrame(summary_rows)
    save_csv(summary_df, os.path.join(output_dir, "mixed_effects_summary.csv"))

    print(f"\n{'='*60}")
    print(f"✅ All results saved to: {output_dir}")
    print(f"   Key files:")
    print(f"   - mixed_effects_summary.csv")
    print(f"   - {args.response_vars[0]}/mixed_effects_model.json")
    print(f"   - {args.response_vars[0]}/fixed_effects.csv")
    print(f"   - {args.response_vars[0]}/leave_one_family_out_sensitivity.csv")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
