# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
双中介分析（Dual Mediation Analysis）— 阶段 3.1（独立脚本）
============================================================

**v4.0 变更**: 移除 infer_feature_shape，数据加载取自 SEP + IB JSON 结果。

**输入**：
  results/01_Step1_SEP/sep_spectral_all_models.json
  results/02_Step1_MINE/ib_mine_all_models.json
  （可选）现有 Layer 3 下游性能 CSV

**输出**：
  results/03_Step2_Dual_Mediation/dual_mediation_results.json
  results/03_Step2_Dual_Mediation/dual_mediation_summary.csv
  figures/fig_dual_mediation_path.png

**版本**：v4.0
"""

from result_saver import save_both
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from utils.data_loader import load_or_generate_features
from utils.saver import save_json, save_csv, print_summary_table
from utils.config import Config


def sobel_test(a, b, sa, sb):
    # a, b = np.atleast_1d(a), np.atleast_1d(b)
    indirect = a * b
    se = np.sqrt(b ** 2 * sa ** 2 + a ** 2 * sb ** 2)
    z = indirect / (se + 1e-12)
    p = 2 * (1 - stats.norm.cdf(np.abs(z)))
    return float(z), float(p)


def mediation_analysis(x, m, y):
    n = len(x)
    a_slope, a_intercept, _, _, _ = stats.linregress(x, m)
    a_se = (np.sqrt(np.sum((m - (a_intercept + a_slope * x)) ** 2) / (n - 2))
            / np.sqrt(np.sum((x - x.mean()) ** 2)))

    X_full = np.column_stack([np.ones(n), x, m])
    beta_full = np.linalg.lstsq(X_full, y, rcond=None)[0]
    b, c_prime = beta_full[2], beta_full[1]
    c_intercept = beta_full[0]

    c_slope, _, _, _, _ = stats.linregress(x, y)
    c = c_slope

    y_residuals = y - (c_intercept + c_slope * x + b * m)
    b_se = (np.sqrt(np.sum(y_residuals ** 2) / (n - 3))
            / np.sqrt(np.sum((m - m.mean()) ** 2)))

    indirect = a_slope * b
    sobel_z, sobel_p = sobel_test(a_slope, b, a_se, b_se)

    return {
        'a': float(a_slope), 'a_se': float(a_se),
        'b': float(b), 'b_se': float(b_se),
        'c': float(c), 'c_prime': float(c_prime),
        'indirect': float(indirect), 'direct': float(c_prime),
        'total': float(c),
        'mediation_ratio': float(indirect / (c + 1e-8)),
        'sobel_z': sobel_z, 'sobel_p': sobel_p,
    }


def dual_mediation(paradigm, r3_proxy, ify, downstream, downstream_name='kNN_Top1'):
    path_r3 = mediation_analysis(paradigm, r3_proxy, downstream)
    path_r3['path'] = 'Paradigm -> LC(1D-spectral-proxy) -> Downstream'
    path_r3['mediator'] = 'LC (1D feature spectral)'
    path_r3['downstream'] = downstream_name

    path_ify = mediation_analysis(paradigm, ify, downstream)
    path_ify['path'] = 'Paradigm -> I(F;Y) -> Downstream'
    path_ify['mediator'] = 'I(F;Y) (information)'
    path_ify['downstream'] = downstream_name

    n = len(paradigm)
    X_full = np.column_stack([np.ones(n), paradigm, r3_proxy, ify])
    beta_full = np.linalg.lstsq(X_full, downstream, rcond=None)[0]
    b_r3, b_ify, c_prime_dual = beta_full[2], beta_full[3], beta_full[1]

    a_r3, _, _, _, _ = stats.linregress(paradigm, r3_proxy)
    a_ify, _, _, _, _ = stats.linregress(paradigm, ify)
    c_total, _, _, _, _ = stats.linregress(paradigm, downstream)
    indirect_dual = a_r3 * b_r3 + a_ify * b_ify
    med_dual = indirect_dual / (c_total + 1e-8)

    path_dual = {
        'path': 'Paradigm -> [LC, I(F;Y)] -> Downstream (parallel)',
        'mediator': 'LC + I(F;Y) (parallel)',
        'downstream': downstream_name,
        'a': float(a_r3), 'a_se': 0.0, 'b': float(b_r3), 'b_se': 0.0,
        'c': float(c_total), 'c_prime': float(c_prime_dual),
        'indirect': float(indirect_dual), 'direct': float(c_prime_dual),
        'total': float(c_total), 'mediation_ratio': float(med_dual),
        'sobel_z': 0.0, 'sobel_p': 1.0,
    }

    return pd.DataFrame([path_r3, path_ify, path_dual])


def partial_correlation(x, y, covariates):
    n = len(x)

    def residualize(target, cov):
        X_design = np.column_stack([np.ones(n), cov])
        beta, _, _, _ = np.linalg.lstsq(X_design, target, rcond=None)
        return target - X_design @ beta

    x_r, y_r = residualize(x, covariates), residualize(y, covariates)
    r, p = stats.pearsonr(x_r, y_r)
    return {'partial_r': float(r), 'p_value': float(p), 'n': n}


def partial_correlation_matrix(df, variables, covariates):
    n_var = len(variables)
    pcorr = np.zeros((n_var, n_var))
    pval = np.zeros((n_var, n_var))
    cov = df[covariates].values
    for i in range(n_var):
        for j in range(n_var):
            if i == j:
                pcorr[i, j] = 1.0;
                pval[i, j] = 0.0
            elif j > i:
                res = partial_correlation(df[variables[i]].values,
                                          df[variables[j]].values, cov)
                pcorr[i, j] = res['partial_r'];
                pval[i, j] = res['p_value']
                pcorr[j, i] = res['partial_r'];
                pval[j, i] = res['p_value']
    return (pd.DataFrame(pcorr, index=variables, columns=variables),
            pd.DataFrame(pval, index=variables, columns=variables))


def load_combined_results(config_obj: Config):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    sep_path = os.path.join(result_dir, 'results', '10_step1_sep_spectral_analysis', 'sep_spectral_all_models.json')
    ib_path = os.path.join(result_dir, 'results', '10_Step2_mine_estimator', 'ib_mine_all_models.json')

    if not os.path.exists(sep_path):
        raise FileNotFoundError(f"SEP 结果不存在：{sep_path}")
    if not os.path.exists(ib_path):
        raise FileNotFoundError(f"IB 结果不存在：{ib_path}")

    with open(sep_path, 'r', encoding='utf-8') as f:
        sep_data = json.load(f)
    with open(ib_path, 'r', encoding='utf-8') as f:
        ib_data = json.load(f)

    rows = []
    for model_key in sep_data:
        for cat in ['Remote-sensing scenes', 'Natural scenes']:
            for ds_name, ds_data in sep_data[model_key][cat].items():
                if ds_data is None or ds_data.get('LC') is None:
                    continue
                ib_ds = ib_data.get(model_key, {}).get(cat, {}).get(ds_name)
                if ib_ds is None or ib_ds.get('status') != 'success':
                    continue
                rows.append({
                    'model': model_key, 'dataset': ds_name, 'category': cat,
                    'paradigm': sep_data[model_key].get('paradigm', 'Unknown'),
                    'domain': sep_data[model_key].get('domain', 'Unknown'),
                    'LC': ds_data['LC'], 'H_spec': ds_data['H_spec'],
                    'SD': ds_data['SD'],
                    'ixf': ib_ds['ixf_mean'], 'ify': ib_ds['ify_mean'],
                    'ib_ratio': ib_ds['ib_ratio_mean'],
                })
    return pd.DataFrame(rows)


def plot_dual_mediation_path(result_df, save_path):
    fig, ax = plt.subplots(figsize=(10, 6))
    nodes = {
        'Paradigm': (0, 0.5), 'LC': (0.4, 0.8),
        'I(F;Y)': (0.4, 0.2), 'Downstream': (0.85, 0.5),
    }
    for name, (x, y) in nodes.items():
        ax.scatter(x, y, s=3000, c='lightblue', edgecolors='black', zorder=3)
        ax.text(x, y, name, ha='center', va='center', fontsize=12,
                fontweight='bold', zorder=4)

    r3_row = result_df[result_df['mediator'].str.contains('LC', na=False)].iloc[0]
    ify_row = result_df[result_df['mediator'].str.contains(r'I\(F;Y\)', na=False, regex=True)]
    ify_row = ify_row.iloc[0] if not ify_row.empty else r3_row

    a_r3, b_r3 = r3_row['a'], r3_row['b']
    a_ify, b_ify = ify_row['a'], ify_row['b']
    c_prime = r3_row['c_prime']

    ax.annotate('', xy=nodes['LC'], xytext=nodes['Paradigm'],
                arrowprops=dict(arrowstyle='->', color='blue', lw=2))
    ax.text(0.15, 0.72, f'a={a_r3:.3f}', fontsize=10, color='blue', fontweight='bold')
    ax.annotate('', xy=nodes['Downstream'], xytext=nodes['LC'],
                arrowprops=dict(arrowstyle='->', color='blue', lw=2))
    ax.text(0.62, 0.72, f'b={b_r3:.3f}', fontsize=10, color='blue', fontweight='bold')
    ax.annotate('', xy=nodes['I(F;Y)'], xytext=nodes['Paradigm'],
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
    ax.text(0.15, 0.28, f'a={a_ify:.3f}', fontsize=10, color='red', fontweight='bold')
    ax.annotate('', xy=nodes['Downstream'], xytext=nodes['I(F;Y)'],
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
    ax.text(0.62, 0.28, f'b={b_ify:.3f}', fontsize=10, color='red', fontweight='bold')
    ax.annotate('', xy=nodes['Downstream'], xytext=nodes['Paradigm'],
                arrowprops=dict(arrowstyle='->', color='gray', lw=1, linestyle='--', alpha=0.5))
    ax.text(0.42, 0.42, f"c'={c_prime:.3f}", fontsize=9, color='gray')

    med_r3, med_ify = r3_row['mediation_ratio'], ify_row['mediation_ratio']
    ax.text(0.5, 0.05,
            f"LC mediation: {med_r3 * 100:.1f}%   |   I(F;Y) mediation: {med_ify * 100:.1f}%",
            ha='center', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.set_xlim(-0.05, 1.0);
    ax.set_ylim(0, 1.0)
    ax.set_title('Dual Mediation: 1D-Feature-Spectrum + Information Pathways',
                 fontsize=14, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_both(plt, save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"🖼️  双中介路径图: {save_path}")


def get_save_paths(config_obj):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    dual_dir = os.path.join(result_dir, 'results', '10_Step3_dual_mediation_analysis')
    os.makedirs(dual_dir, exist_ok=True)
    return {
        'json': os.path.join(dual_dir, 'dual_mediation_results.json'),
        'csv_summary': os.path.join(dual_dir, 'dual_mediation_summary.csv'),
        'csv_pcorr': os.path.join(dual_dir, 'partial_correlation.csv'),
        'csv_pval': os.path.join(dual_dir, 'partial_correlation_pvalues.csv'),
        'fig': os.path.join(dual_dir, 'fig_dual_mediation_path.png'),
    }


def main():
    parser = argparse.ArgumentParser(description='Dual mediation analysis - Stage 3.1')
    parser.add_argument('--downstream', type=str, default=None,
                        help='Downstream-performance CSV path (optional)')
    args = parser.parse_args()

    cfg = Config()
    paths = get_save_paths(cfg)

    try:
        df = load_combined_results(cfg)
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        return

    paradigm_map = {'SS-Discriminative': 0, 'MIM': 1, 'Supervised': 2}
    df['paradigm_code'] = df['paradigm'].map(paradigm_map)
    df = df.dropna(subset=['paradigm_code'])

    paradigm = df['paradigm_code'].values
    r3 = df['LC'].values
    ify = df['ify'].values

    results_all = []
    if args.downstream and os.path.exists(args.downstream):
        try:
            down_df = pd.read_csv(args.downstream)
            merged = df.merge(down_df, on=['model', 'dataset'], how='left')
            for dn in ['knn_top1', 'nmi']:
                if dn in merged.columns:
                    valid = merged[dn].notna()
                    if valid.sum() >= 3:
                        dm = dual_mediation(
                            merged.loc[valid, 'paradigm_code'].values,
                            merged.loc[valid, 'LC'].values,
                            merged.loc[valid, 'ify'].values,
                            merged.loc[valid, dn].values, downstream_name=dn)
                        results_all.append(dm)
        except Exception as e:
            print(f"⚠️  加载下游数据失败: {e}")

    if not results_all:
        print("Use ib_ratio as a proxy downstream metric for the mediation demo")
        dm = dual_mediation(paradigm, r3, ify, df['ib_ratio'].values,
                            downstream_name='ib_ratio_proxy')
        results_all.append(dm)

    result_df = pd.concat(results_all, ignore_index=True)
    save_csv(result_df, paths['csv_summary'])
    save_json(result_df.to_dict(orient='records'), paths['json'])

    variables = [v for v in ['LC', 'H_spec', 'SD', 'ixf', 'ify', 'ib_ratio']
                 if v in df.columns]
    covariates = [c for c in ['paradigm_code'] if c in df.columns]
    if variables and covariates:
        pcorr_df, pval_df = partial_correlation_matrix(df, variables, covariates)
        save_csv(pcorr_df, paths['csv_pcorr'], float_format='%.4f')
        save_csv(pval_df, paths['csv_pval'], float_format='%.4e')

    if not result_df.empty:
        plot_dual_mediation_path(result_df, paths['fig'])

    print_summary_table(
        result_df,
        columns=['path', 'mediator', 'a', 'b', 'indirect',
                 'mediation_ratio', 'sobel_z', 'sobel_p'],
        title="Dual mediation analysis (1D spectrum plus information bottleneck)"
    )


if __name__ == '__main__':
    main()
