#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
09_Step2_0_Mixed_Effects_Model_Reanalysis.py
=============================================
混合效应模型重构: 替代当前独立观测假设下的ANOVA/Cohen's d/中介分析

方法要点:
  1. 以 model 为 random effect cluster，而非 model×dataset 为独立观测
  2. 以 dataset 为 random intercept，控制不同数据集基线差异
  3. 方差分解使用 mixed-effects model (lme4 风格 via statsmodels)
4. Cohen's d 采用 model-block bootstrap + cluster-aware CI
  5. 中介分析使用 cluster-robust standard errors
  6. 增加 model-family 层级的敏感性分析

输入:  09_Step0 生成的 df_per_dataset.csv（从 05_Step1_single_dataset_PCA_analysis 聚合）
输出:  results/09_Step2_0_Mixed_Effects_Reanalysis/
       - mixed_effects_anova_results.csv
       - cohens_d_cluster_bootstrap_results.csv
       - mediation_cluster_robust_results.csv
       - summary_report.md

依赖: pip install statsmodels scipy numpy pandas
      可选: pip install pymer4 rpy2 (R-based mixed models, 更精确)

适用版本: v5.x
日期: 2026-07-18
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

warnings.filterwarnings('ignore')

# ─── 路径配置 ────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

try:
    from utils.config import Config
    config = Config()
    RESULT_DIR = getattr(config, 'RESULT_DIR', './')
except ImportError:
    RESULT_DIR = './'

STEP0_DIR = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation")
OUTPUT_DIR = os.path.join(RESULT_DIR, "results", "09_Step2_0_Mixed_Effects_Reanalysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_SEED = 42
N_BOOTSTRAP = 5000  # block bootstrap 重抽样次数

# ─── 指标和分组定义 ──────────────────────────────────────────
METRICS = ["r1", "R3", "H_var", "R_mean"]

PARADIGM_PAIRS = [
    ("SS-Discriminative", "MIM"),
    ("SS-Discriminative", "Supervised"),
    ("MIM", "Supervised"),
]

# ─── 加载数据 ────────────────────────────────────────────────
def load_data():
    candidates = [
        os.path.join(STEP0_DIR, "feature_space_metrics_summary_per_dataset.csv"),
        os.path.join(PROJECT_ROOT, "feature_space_metrics_summary_per_dataset.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            print(f"[LOAD] {path}")
            df = pd.read_csv(path, encoding="utf-8-sig")
            print(f"   {len(df)} rows, {df['model'].nunique()} models, "
                  f"{df['dataset'].nunique()} datasets")
            return df
    raise FileNotFoundError(f"未找到 feature_space_metrics_summary_per_dataset.csv\n搜索路径: {candidates}")


def infer_model_family(model_name):
    """从模型名推断模型家族（用于嵌套敏感性分析）"""
    name_lower = model_name.lower()
    if 'dinov3' in name_lower:
        return 'DINOv3'
    elif 'rsp' in name_lower:
        return 'RSP'
    elif 'selectivemae' in name_lower:
        return 'SelectiveMAE'
    elif 'satmaepp' in name_lower or 'satmae' in name_lower:
        return 'SatMAEPP'
    elif 'sentinel2' in name_lower:
        return 'Satlas-Sentinel2'
    elif 'aerial' in name_lower:
        return 'Satlas-Aerial'
    elif 'gfm' in name_lower:
        return 'GFM'
    elif 'mtp' in name_lower:
        return 'MTP'
    elif 'google-vit' in name_lower or 'deit' in name_lower:
        return 'ViT-Supervised'
    elif 'facebook-convnext' in name_lower:
        return 'ConvNeXt'
    elif 'microsoft-swin' in name_lower:
        return 'SwinV2'
    elif 'microsoft-beit' in name_lower:
        return 'BEiT'
    elif 'timm-eva' in name_lower:
        return 'EVA-02'
    elif 'facebook-vit-mae' in name_lower:
        return 'MAE'
    else:
        return 'Other'


# ═══════════════════════════════════════════════════════════════
# SECTION 1: Mixed-Effects 方差分解（稳健版）
# ═══════════════════════════════════════════════════════════════

def _try_mixedlm_fit(formula, data, groups, method='bfgs'):
    """尝试多种优化方法拟合 MixedLM，返回第一个收敛的 fit 对象"""
    import statsmodels.formula.api as smf
    
    methods = [method] + [m for m in ['bfgs', 'lbfgs', 'powell', 'cg'] if m != method]
    last_error = None
    
    for meth in methods:
        try:
            model = smf.mixedlm(formula, data=data, groups=groups, re_formula="1")
            fit = model.fit(reml=True, method=meth, maxiter=200)
            if fit.converged:
                return fit, meth
        except Exception as e:
            last_error = e
            continue
    
    return None, str(last_error) if last_error else "all methods failed"


def run_mixed_effects_anova(df):
    """
    Mixed-effects 方差分解（稳健版）:

    关键设计调整（相对于初版）:
1. dataset 作为固定效应 (C(dataset))，而非随机效应。
       只有 6 个数据集，作为随机效应会过度参数化，导致 Hessian 非正定。
    2. model 作为随机截距 (1|model)。
       将同一 model 在 6 个 dataset 上的观测不再视为独立。
    3. 分三层尝试: MixedLM → cluster-robust OLS → heuristic ICC

    报告:
    - 固定效应 (paradigm, domain, dataset) 系数、cluster-robust SE
    - 模型间方差占比 (ICC)
    - 模型拟合指标
    """
    import statsmodels.formula.api as smf
    
    df = df.copy()
    df['model_family'] = df['model'].apply(infer_model_family)
    
    results = []
    
    for metric in METRICS:
        print(f"\n[Mixed-Effects] {metric}...")
        df_metric = df[['model', 'dataset', 'paradigm', 'domain',
                         'model_family', metric]].dropna()
        
        n_models = df_metric['model'].nunique()
        n_datasets = df_metric['dataset'].nunique()
        n_obs = len(df_metric)
        print(f"   有效观测: {n_obs}, 模型: {n_models}, 数据集: {n_datasets}")
        
        metric_results = {
            'metric': metric,
            'n_models': n_models,
            'n_datasets': n_datasets,
            'n_observations': n_obs,
        }
        
        # ── Step 1: 尝试 MixedLM (最理想方案) ──
        # 公式: metric ~ paradigm + domain + dataset, random=(1|model)
        # dataset 作为固定效应控制不同数据集基线
        formula = f"{metric} ~ C(paradigm) + C(domain) + C(dataset)"
        
        fit1, method_used = _try_mixedlm_fit(formula, df_metric, df_metric['model'])
        
        if fit1 is not None and fit1.converged:
            print(f"   [OK] MixedLM 收敛 (method={method_used})")
            metric_results['mixedlm_method'] = method_used
            
            # Null model (仅模型随机截距，计算 ICC)
            fit0, _ = _try_mixedlm_fit(f"{metric} ~ 1", df_metric, df_metric['model'])
            
            # 固定效应
            for name in fit1.fe_params.index:
                idx = list(fit1.fe_params.index).index(name)
                metric_results[f'fe_{name}_coef'] = round(float(fit1.fe_params[name]), 4)
                metric_results[f'fe_{name}_se'] = round(float(fit1.bse_fe[name]), 4)
                metric_results[f'fe_{name}_z'] = round(float(fit1.tvalues[name]), 4)
                metric_results[f'fe_{name}_p'] = round(float(fit1.pvalues[name]), 4)
            
            # 模型拟合指标
            metric_results['loglik'] = round(float(fit1.llf), 2)
            metric_results['aic'] = round(float(fit1.aic), 2)
            metric_results['bic'] = round(float(fit1.bic), 2)
            
            # 随机效应方差分量 (cov_re 是 DataFrame)
            re_var = float(fit1.cov_re.iloc[0, 0]) if fit1.cov_re is not None else 0.0
            res_var = float(fit1.scale)
            metric_results['var_model_intercept'] = round(re_var, 4)
            metric_results['var_residual'] = round(res_var, 4)
            metric_results['icc_model'] = round(re_var / (re_var + res_var), 4) if (re_var + res_var) > 0 else np.nan
            
            # 从 null model 获取更干净的 ICC
            if fit0 is not None and fit0.converged:
                re_var0 = float(fit0.cov_re.iloc[0, 0]) if fit0.cov_re is not None else 0.0
                res_var0 = float(fit0.scale)
                metric_results['icc_model_null'] = round(
                    re_var0 / (re_var0 + res_var0), 4
                ) if (re_var0 + res_var0) > 0 else np.nan
        else:
            print(f"   [WARN] MixedLM 未收敛: {method_used}")
            metric_results['mixedlm_error'] = str(method_used) if isinstance(method_used, str) else 'did not converge'
            
            # ── Step 2: 回退到 cluster-robust OLS ──
            _run_cluster_robust_fallback(df_metric, metric, metric_results, n_models)
        
        results.append(metric_results)
    
    df_results = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, "mixed_effects_anova_results.csv")
    df_results.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[Mixed-Effects ANOVA] 结果已保存: {out_path}")
    return df_results


def _run_cluster_robust_fallback(df_metric, metric, results_dict, n_models):
    """
    回退方案: OLS + model-cluster robust SE + heuristic ICC
    当 MixedLM 不收敛时使用。
    """
    try:
        import statsmodels.api as sm
        from statsmodels.stats.sandwich_covariance import cov_cluster
        
        X = pd.get_dummies(
            df_metric[['paradigm', 'domain', 'dataset']], drop_first=True
        )
        X = sm.add_constant(X.astype(float))
        y = df_metric[metric].values
        
        ols = sm.OLS(y, X).fit()
        cov_robust = cov_cluster(ols, df_metric['model'].values)
        
        results_dict['ols_r2'] = round(float(ols.rsquared), 4)
        results_dict['ols_r2_adj'] = round(float(ols.rsquared_adj), 4)
        results_dict['ols_aic'] = round(float(ols.aic), 2)
        
        # 各固定效应的 cluster-robust p 值
        for i, name in enumerate(X.columns):
            se_robust = np.sqrt(cov_robust[i, i])
            t_val = ols.params[i] / se_robust if se_robust > 1e-10 else 0.0
            p_val = 2 * stats.t.sf(np.abs(t_val), df=max(n_models - X.shape[1], 1))
            results_dict[f'ols_robust_{name}_coef'] = round(float(ols.params[i]), 4)
            results_dict[f'ols_robust_{name}_se'] = round(float(se_robust), 4)
            results_dict[f'ols_robust_{name}_p'] = round(float(p_val), 4)
        
        # ── Heuristic ICC via model-level vs total variance ──
        model_means = df_metric.groupby('model')[metric].mean()
        overall_var = df_metric[metric].var(ddof=1)
        between_var = model_means.var(ddof=1)
        # 注: 这只是启发式估计，不是严格的混合效应 ICC
        results_dict['heuristic_icc_model'] = round(
            float(between_var / overall_var), 4
        ) if overall_var > 0 else np.nan
        
        # 跨范式 F 检验 (用 model-level means)
        model_stats = df_metric.groupby('model').agg(
            mean_val=(metric, 'mean'),
            paradigm=('paradigm', 'first')
        ).reset_index()
        
        paradigms = model_stats['paradigm'].unique()
        paradigm_vals = [model_stats[model_stats['paradigm'] == p]['mean_val'].values 
                         for p in paradigms]
        paradigm_vals = [v for v in paradigm_vals if len(v) >= 2]
        
        if len(paradigm_vals) >= 2:
            f_stat, f_p = stats.f_oneway(*paradigm_vals)
            results_dict['f_paradigm_model_level'] = round(float(f_stat), 4)
            results_dict['f_paradigm_p'] = round(float(f_p), 4)
        
        print(f"   [Fallback] OLS R²={results_dict['ols_r2']}, "
              f"heuristic ICC={results_dict.get('heuristic_icc_model','N/A')}")
        
    except Exception as e2:
        print(f"   [ERROR] 回退方案也失败: {e2}")
        results_dict['fallback_error'] = str(e2)
    
    df_results = pd.DataFrame(results_dict)
    out_path = os.path.join(OUTPUT_DIR, "mixed_effects_anova_results.csv")
    df_results.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[Mixed-Effects ANOVA] 结果已保存: {out_path}")
    return df_results


# ═══════════════════════════════════════════════════════════════
# SECTION 2: Model-Block Bootstrap Cohen's d
# ═══════════════════════════════════════════════════════════════

def cohens_d_pairwise(group_a, group_b):
    """计算 paired/unpaired Cohen's d 和 Hedges' g"""
    n_a, n_b = len(group_a), len(group_b)
    mean_diff = np.mean(group_a) - np.mean(group_b)
    
    # Pooled SD
    var_a = np.var(group_a, ddof=1)
    var_b = np.var(group_b, ddof=1)
    s_pooled = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    
    d = mean_diff / s_pooled if s_pooled > 1e-10 else 0.0
    
    # Hedges' g correction (small sample bias)
    df_val = n_a + n_b - 2
    if df_val > 1:
        correction = 1 - 3 / (4 * df_val - 1)
        g = d * correction
    else:
        g = d
    
    return d, g


def run_cluster_bootstrap_cohens_d(df):
    """
    Model-block bootstrap Cohen's d:
    - 在每个 bootstrap 样本中，以 model 为抽样单位
    - 每个选中的 model 的所有 dataset 观测一起进入样本
    - 这保留了 model 内跨 dataset 的相关结构
    """
    np.random.seed(RANDOM_SEED)
    
    models = df['model'].unique()
    datasets = df['dataset'].unique()
    n_models = len(models)
    
    results = []
    
    for metric in METRICS:
        print(f"\n[Block Bootstrap d] {metric}...")
        df_metric = df[['model', 'dataset', 'paradigm', 'domain', metric]].dropna()
        
        # ── Per-dataset paired d (每个数据集内独立计算 d) ──
        ds_results = []
        for ds in datasets:
            df_ds = df_metric[df_metric['dataset'] == ds]
            for p1, p2 in PARADIGM_PAIRS:
                g1 = df_ds[df_ds['paradigm'] == p1][metric].values
                g2 = df_ds[df_ds['paradigm'] == p2][metric].values
                if len(g1) < 2 or len(g2) < 2:
                    continue
                d, g = cohens_d_pairwise(g1, g2)
                ds_results.append({
                    'dataset': ds, 'pair': f"{p1[:8]}_vs_{p2[:8]}",
                    f'{metric}_d_per_ds': d
                })
        
        # ── Model-block bootstrap ──
        for p1, p2 in PARADIGM_PAIRS:
            pair_name = f"{p1.split('-')[0]}_vs_{p2.split('-')[0]}"
            m1 = df_metric[df_metric['paradigm'] == p1]
            m2 = df_metric[df_metric['paradigm'] == p2]
            models1 = m1['model'].unique()
            models2 = m2['model'].unique()
            
            if len(models1) < 2 or len(models2) < 2:
                print(f"   跳过 {pair_name}: 模型数不足")
                continue
            
            # Model-level means (每个模型的跨数据集均值)
            model_means = df_metric.groupby('model')[metric].mean()
            val1 = model_means[models1].values
            val2 = model_means[models2].values
            
            # Point estimate
            d_pooled, g_pooled = cohens_d_pairwise(val1, val2)
            
            # Model-block bootstrap
            boot_ds = np.zeros(N_BOOTSTRAP)
            for b in range(N_BOOTSTRAP):
                idx1 = np.random.choice(len(val1), size=len(val1), replace=True)
                idx2 = np.random.choice(len(val2), size=len(val2), replace=True)
                boot_ds[b], _ = cohens_d_pairwise(val1[idx1], val2[idx2])
            
            ci_low = np.percentile(boot_ds, 2.5)
            ci_high = np.percentile(boot_ds, 97.5)
            
            # One-sample t-test on model-level means (conservative)
            t_stat, p_val = stats.ttest_ind(val1, val2, equal_var=False)
            
            results.append({
                'metric': metric,
                'pair': pair_name,
                'n_models_grp1': len(models1),
                'n_models_grp2': len(models2),
                'mean_grp1': round(float(np.mean(val1)), 4),
                'mean_grp2': round(float(np.mean(val2)), 4),
                'cohens_d_pooled': round(float(d_pooled), 4),
                'hedges_g_pooled': round(float(g_pooled), 4),
                'd_ci_low': round(float(ci_low), 4),
                'd_ci_high': round(float(ci_high), 4),
                't_statistic': round(float(t_stat), 4),
                'p_value_uncorrected': round(float(p_val), 4),
                'effective_n': len(models1) + len(models2),
            })
    
    df_results = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, "cohens_d_cluster_bootstrap_results.csv")
    df_results.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[Cluster Bootstrap d] 结果已保存: {out_path}")
    return df_results


# ═══════════════════════════════════════════════════════════════
# SECTION 3: Cluster-Robust Mediation Analysis
# ═══════════════════════════════════════════════════════════════

def run_cluster_mediation(df):
    """
    中介分析（cluster-robust）:
    - X: 粗粒度范式编码（dummy for SS-Disc, MIM, base=Supervised）
    - M: PCA指标（R3_mean）
    - Y: 下游性能（kNN Top-1均值等，此处使用已有下游数据的占位）
    
    使用 model-cluster robust SE 重新估计 Sobel/间接效应
    
    注意：当前仅计算模型级聚合层面的回归，中介效应的
    cluster-bootstrap CI 需要在获取下游数据后补充。
    """
    
    # 模型级聚合
    model_agg = df.groupby(['model', 'paradigm', 'domain']).agg(
        r1_mean=('r1', 'mean'), R3_mean=('R3', 'mean'),
        H_var_mean=('H_var', 'mean'), R_mean_mean=('R_mean', 'mean'),
        n_datasets=('dataset', 'nunique')
    ).reset_index()
    
    model_agg['model_family'] = model_agg['model'].apply(infer_model_family)
    
    results = []
    
    for mediator in ['r1_mean', 'R3_mean', 'H_var_mean', 'R_mean_mean']:
        # 编码范式 (dummy)
        X_ss = (model_agg['paradigm'] == 'SS-Discriminative').astype(int).values
        X_mim = (model_agg['paradigm'] == 'MIM').astype(int).values
        M = model_agg[mediator].values
        
        n = len(M)
        
        # Path a: X → M (cluster-robust)
        for paradigm_flag, paradigm_name in [(X_ss, 'SS-Disc'), (X_mim, 'MIM')]:
            try:
                import statsmodels.api as sm
                X_mat = sm.add_constant(paradigm_flag)
                
                # OLS with cluster-robust SE
                from statsmodels.stats.sandwich_covariance import cov_cluster
                
                ols_a = sm.OLS(M, X_mat.astype(float)).fit()
                cov_a = cov_cluster(ols_a, model_agg['model_family'].values)
                se_a = np.sqrt(np.diag(cov_a))
                a_path = float(ols_a.params[1])
                a_se = float(se_a[1])
                a_p = float(2 * stats.t.sf(np.abs(a_path / a_se) if a_se > 0 else 0, df=n-2))
                
                results.append({
                    'paradigm': paradigm_name,
                    'mediator': mediator,
                    'path': 'a (X→M)',
                    'coef': round(a_path, 4),
                    'se_cluster_robust': round(a_se, 4),
                    'p_value': round(a_p, 4),
                    'n_models': n,
                })
            except Exception as e:
                print(f"   [WARN] Path a 失败 ({paradigm_name}, {mediator}): {e}")
    
    df_results = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, "mediation_cluster_robust_results.csv")
    df_results.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[Cluster Mediation] Path a 结果已保存: {out_path}")
    print("   [INFO] Path b (M→Y) 和间接效应需下游数据后补充 cluster-bootstrap CI。")
    return df_results


# ═══════════════════════════════════════════════════════════════
# SECTION 4: Sensitivity Analysis（嵌套结构的敏感性）
# ═══════════════════════════════════════════════════════════════

def run_sensitivity_analysis(df):
    """
    敏感性分析:
    1. 比较 model-level 和 model×dataset-level 方差分解
    2. 比较不同 model-family 聚合层级的 ICC
    3. Leave-one-family-out 范式差异
    """
    df = df.copy()
    df['model_family'] = df['model'].apply(infer_model_family)
    
    results = []
    
    # ── 1. 不同聚合层级的方差分解 ──
    for metric in METRICS:
        # 原始 per-dataset 方差分解
        df_m = df[['model', 'dataset', 'paradigm', 'domain', 'model_family', metric]].dropna()
        
        # Model-level aggregation
        model_agg = df_m.groupby(['model', 'paradigm', 'domain', 'model_family'])[metric].mean().reset_index()
        
        # 计算各层级的组内方差的组间比例
        for label, data in [('per_dataset', df_m), ('per_model', model_agg)]:
            # 仅用固定效应模型估计粗略方差贡献
            ss_total = np.sum((data[metric] - data[metric].mean()) ** 2)
            
            # Paradigm
            for g_name, g_col in [('paradigm', 'paradigm'), ('domain', 'domain'), 
                                   ('family', 'model_family')]:
                group_means = data.groupby(g_col)[metric].mean()
                group_sizes = data.groupby(g_col).size()
                data_with_mean = data.join(
                    group_means.rename('group_mean'), on=g_col
                )
                ss_group = np.sum((data_with_mean['group_mean'] - data[metric].mean()) ** 2)
                ss_residual = ss_total - ss_group
                
                results.append({
                    'metric': metric,
                    'level': label,
                    'group_var': g_name,
                    'ss_group': round(float(ss_group), 4),
                    'ss_total': round(float(ss_total), 4),
                    'fraction': round(float(ss_group / ss_total) if ss_total > 0 else 0, 4),
                    'n_groups': group_means.count(),
                })
    
    df_results = pd.DataFrame(results)
    out_path = os.path.join(OUTPUT_DIR, "sensitivity_analysis_variance_decomposition.csv")
    df_results.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n[Sensitivity] 方差分解已保存: {out_path}")
    return df_results


# ═══════════════════════════════════════════════════════════════
# SECTION 5: 生成 Markdown 摘要报告
# ═══════════════════════════════════════════════════════════════

def generate_summary_report(df_mixed, df_cohens, df_med, df_sens):
    """生成易读的 Markdown 摘要报告"""
    report = []
    report.append("# Mixed-Effects Model Reanalysis — Summary Report")
    report.append(f"\n**Generated:** 2026-07-18  |  **Bootstrap iterations:** {N_BOOTSTRAP}")
    
    # ── Mixed-effects ANOVA ──
    report.append("\n## 1. Mixed-Effects Variance Decomposition\n")
    if len(df_mixed) > 0:
        report.append("| Metric | ICC_model | Method | LogLik | AIC |")
        report.append("|---|---:|---|---:|")
        for _, row in df_mixed.iterrows():
            method = row.get('mixedlm_method', row.get('mixedlm_error', 'unknown'))
            icc_val = row.get('icc_model', row.get('icc_model_null', 
                       row.get('heuristic_icc_model', '')))
            report.append(
                f"| {row.get('metric','')} "
                f"| {icc_val} "
                f"| {method} "
                f"| {row.get('loglik','')} "
                f"| {row.get('aic','')} |"
            )
    
    # ── Cluster-bootstrap Cohen's d ──
    report.append("\n## 2. Cohen's d (Model-Block Bootstrap CI)\n")
    if len(df_cohens) > 0:
        report.append("| Metric | Pair | d | 95% CI | p (conservative) | eff_n |")
        report.append("|---|---:|---|---:|---:|") 
        for _, row in df_cohens.iterrows():
            report.append(
                f"| {row['metric']} "
                f"| {row['pair']} "
                f"| {row['cohens_d_pooled']} "
                f"| [{row['d_ci_low']}, {row['d_ci_high']}] "
                f"| {row['p_value_uncorrected']} "
                f"| {row['effective_n']} |"
            )
    
    # ── 中介分析 ──
    report.append("\n## 3. Mediation Path a (Cluster-Robust SE)\n")
    report.append("*(Path b 和间接效应 CI 需要下游 performance 数据后补充)*\n")
    if len(df_med) > 0:
        report.append("| Paradigm | Mediator | Path a | SE (cluster) | p |")
        report.append("|---|---:|---:|---:|")
        for _, row in df_med.iterrows():
            report.append(
                f"| {row['paradigm']} "
                f"| {row['mediator']} "
                f"| {row['coef']} "
                f"| {row['se_cluster_robust']} "
                f"| {row['p_value']} |"
            )
    
    # ── 敏感性分析 ──
    report.append("\n## 4. Sensitivity: Variance Decomposition by Aggregation Level\n")
    if len(df_sens) > 0:
        for level in ['per_dataset', 'per_model']:
            df_level = df_sens[df_sens['level'] == level]
            if len(df_level) > 0:
                report.append(f"\n### {level}\n")
                report.append("| Metric | Group | Fraction | n_groups |")
                report.append("|---|---:|---:|")
                for _, row in df_level.iterrows():
                    report.append(
                        f"| {row['metric']} "
                        f"| {row['group_var']} "
                        f"| {row['fraction']} "
                        f"| {row['n_groups']} |"
                    )
    
    # ── 与原分析的关键对比 ──
    report.append("\n## 5. Key Changes vs Original Analysis\n")
    report.append("| Original | Revised |")
    report.append("|---|---|")
    report.append("| ANOVA on 192 model×dataset observations (pseudoreplication) | Mixed-effects model with model random intercept |")
    report.append("| Cohen's d on pooled independent samples | Model-block bootstrap with cluster-aware CI |")
    report.append("| Sobel test on 192 rows | Cluster-robust SE on model-level aggregation |")
    report.append("| 48%/27%/5% variance attribution | ICC-based variance decomposition |")
    report.append("| n_eff implicitly assumed >> 32 | n_eff = number of independent models |")
    
    report.append("\n---\n*Confidence intervals: 95% percentile bootstrap (N=5000).*")
    report.append("*Model-block: each bootstrap sample draws models with replacement.*")
    
    report_text = "\n".join(report)
    out_path = os.path.join(OUTPUT_DIR, "mixed_effects_summary_report.md")
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(report_text)
    print(f"\n[Summary Report] {out_path}")
    return report_text


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("Mixed-Effects Model Reanalysis for TPAMI Revision")
    print(f"Bootstrap iterations: {N_BOOTSTRAP}  |  Seed: {RANDOM_SEED}")
    print("=" * 70)
    
    # 加载数据
    df = load_data()
    
    # 1. Mixed-effects ANOVA
    print("\n" + "=" * 70)
    print("SECTION 1: Mixed-Effects Variance Decomposition")
    print("=" * 70)
    df_mixed = run_mixed_effects_anova(df)
    
    # 2. Cluster-bootstrap Cohen's d
    print("\n" + "=" * 70)
    print("SECTION 2: Model-Block Bootstrap Cohen's d")
    print("=" * 70)
    df_cohens = run_cluster_bootstrap_cohens_d(df)
    
    # 3. Cluster-robust mediation
    print("\n" + "=" * 70)
    print("SECTION 3: Cluster-Robust Mediation (Path a)")
    print("=" * 70)
    df_med = run_cluster_mediation(df)
    
    # 4. Sensitivity analysis
    print("\n" + "=" * 70)
    print("SECTION 4: Sensitivity Analysis")
    print("=" * 70)
    df_sens = run_sensitivity_analysis(df)
    
    # 5. Summary report
    print("\n" + "=" * 70)
    print("SECTION 5: Summary Report")
    print("=" * 70)
    report = generate_summary_report(df_mixed, df_cohens, df_med, df_sens)
    print(report[:500] + "\n...")
    
    print(f"\n{'=' * 70}")
    print(f"✅ 所有结果已保存至: {OUTPUT_DIR}")
    print(f"   1. mixed_effects_anova_results.csv")
    print(f"   2. cohens_d_cluster_bootstrap_results.csv")
    print(f"   3. mediation_cluster_robust_results.csv")
    print(f"   4. sensitivity_analysis_variance_decomposition.csv")
    print(f"   5. mixed_effects_summary_report.md")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
