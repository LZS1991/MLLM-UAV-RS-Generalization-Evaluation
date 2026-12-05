# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
跨工具交叉验证（阶段 3.2，独立脚本）
========================================

**v4.0 变更**: 移除 infer_feature_shape，直接从 SEP + IB JSON 加载。

**输入**：
  results/01_Step1_SEP/sep_spectral_all_models.json
  results/02_Step1_MINE/ib_mine_all_models.json

**输出**：
  results/04_Step3_Cross_Tool/cross_tool_*.csv
  figures/fig_cross_tool_spearman.png
  figures/fig_anomaly_dual_diagnosis.png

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
from tqdm import tqdm

from utils.data_loader import load_or_generate_features
from utils.saver import save_json, save_csv, print_summary_table
from utils.config import Config, get_cmap


def compute_spearman_matrix(df, variables):
    n = len(variables)
    rho = np.zeros((n, n));
    pval = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                rho[i, j] = 1.0;
                pval[i, j] = 0.0
            elif j > i:
                valid = df[[variables[i], variables[j]]].dropna()
                if len(valid) < 3:
                    rho[i, j] = rho[j, i] = np.nan
                    pval[i, j] = pval[j, i] = np.nan
                else:
                    r, p = stats.spearmanr(valid[variables[i]], valid[variables[j]])
                    rho[i, j] = r;
                    pval[i, j] = p
                    rho[j, i] = r;
                    pval[j, i] = p
    return (pd.DataFrame(rho, index=variables, columns=variables),
            pd.DataFrame(pval, index=variables, columns=variables))


def plot_spearman_heatmap(rho_df, pval_df, save_path):
    n = rho_df.shape[0]
    sig_mask = pval_df.values < 0.05
    annot = np.where(sig_mask, rho_df.round(2).astype(str) + '*',
                     rho_df.round(2).astype(str))
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(rho_df.values, cmap=get_cmap('diverging'), vmin=-1, vmax=1)
    ax.set_xticks(range(n));
    ax.set_yticks(range(n))
    ax.set_xticklabels(rho_df.columns, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(rho_df.index, fontsize=9)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, annot[i, j], ha='center', va='center',
                    color='white' if abs(rho_df.values[i, j]) > 0.5 else 'black',
                    fontsize=9)
    ax.set_title('Cross-Tool Spearman (1D-Feature-Spectrum + IB) (* p<0.05)',
                 fontsize=12, fontweight='bold')
    plt.colorbar(ax.collections[0] if ax.collections else ax.images[0], ax=ax, label='Spearman rho')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_both(plt, save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"🖼️  Spearman热图: {save_path}")


def diagnose_all_anomaly_cases(sep_data, ib_data):
    anomaly_patterns = {
        'GFM/MTP': ['GFM', 'MTP'],
        'Sentinel2_MI': ['Sentinel2.*MI'],
        'D1 decoupled pair (DINOv3)': ['DINOv3-ViT-Large-sat'],
    }
    rows = []
    for case_name, patterns in anomaly_patterns.items():
        for model_key, model_data in sep_data.items():
            if any(p in model_key for p in patterns):
                LC_vals = [];
                H_vals = [];
                ixf_vals = [];
                ify_vals = [];
                ib_vals = []
                for cat in ['Remote-sensing scenes', 'Natural scenes']:
                    for ds, ds_data in model_data[cat].items():
                        if ds_data and ds_data.get('LC') is not None:
                            LC_vals.append(ds_data['LC'])
                            H_vals.append(ds_data.get('H_spec', np.nan))
                            ib_ds = ib_data.get(model_key, {}).get(cat, {}).get(ds)
                            if ib_ds and ib_ds.get('status') == 'success':
                                ixf_vals.append(ib_ds.get('ixf_mean', np.nan))
                                ify_vals.append(ib_ds.get('ify_mean', np.nan))
                                ib_vals.append(ib_ds.get('ib_ratio_mean', np.nan))
                rows.append({
                    'Outlier case': case_name, 'Model': model_key,
                    'Paradigm': model_data.get('paradigm', '?'),
                    'Domain': model_data.get('domain', '?'),
                    'LC_mean': round(np.nanmean(LC_vals), 4) if LC_vals else np.nan,
                    'H_spec_mean': round(np.nanmean(H_vals), 4) if H_vals else np.nan,
                    'I(F;Y)_mean': round(np.nanmean(ify_vals), 4) if ify_vals else np.nan,
                    'IB_ratio_mean': round(np.nanmean(ib_vals), 4) if ib_vals else np.nan,
                })
    return pd.DataFrame(rows)


def plot_anomaly_diagnosis(diag_df, save_path):
    if diag_df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    valid = diag_df.dropna(subset=['LC_mean'])

    if 'LC_mean' in valid.columns and not valid.empty:
        ax = axes[0]
        ax.bar(range(len(valid)), valid['LC_mean'], color='steelblue', alpha=0.8)
        ax.axhline(0.30, color='green', linestyle='--', alpha=0.5)
        ax.axhline(0.70, color='red', linestyle='--', alpha=0.5)
        ax.set_ylabel('LC (1D feature spectral)')
        ax.set_title('1D spectrum (low-dimensional smoothness)')
        ax.set_xticks(range(len(valid)))
        ax.set_xticklabels(valid['Model'], rotation=30, ha='right', fontsize=8)

    if 'I(F;Y)_mean' in valid.columns and not valid.empty:
        ax = axes[1]
        ax.bar(range(len(valid)), valid['I(F;Y)_mean'], color='coral', alpha=0.8)
        ax.axhline(0.05, color='red', linestyle='--', alpha=0.5, label='H_IB3')
        ax.set_ylabel('I(F;Y) [nats]')
        ax.set_title('Information bottleneck')
        ax.set_xticks(range(len(valid)))
        ax.set_xticklabels(valid['Model'], rotation=30, ha='right', fontsize=8)

    if 'IB_ratio_mean' in valid.columns and not valid.empty:
        ax = axes[2]
        ax.bar(range(len(valid)), valid['IB_ratio_mean'], color='mediumseagreen', alpha=0.8)
        ax.set_ylabel('IB_ratio')
        ax.set_title('Information efficiency')
        ax.set_xticks(range(len(valid)))
        ax.set_xticklabels(valid['Model'], rotation=30, ha='right', fontsize=8)

    fig.suptitle('Anomaly Case Dual-Tool Diagnosis (1D-SEP + IB)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_both(plt, save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"🖼️  异常诊断图: {save_path}")


def load_combined_results(config_obj):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    sep_path = os.path.join(result_dir, 'results', '10_Step1_sep_spectral_analysis', 'sep_spectral_all_models.json')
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
                    'paradigm': sep_data[model_key].get('paradigm', '?'),
                    'domain': sep_data[model_key].get('domain', '?'),
                    'LC': ds_data['LC'], 'H_spec': ds_data['H_spec'],
                    'SD': ds_data['SD'], 'ixf': ib_ds['ixf_mean'],
                    'ify': ib_ds['ify_mean'], 'ib_ratio': ib_ds['ib_ratio_mean'],
                })
    return pd.DataFrame(rows), sep_data, ib_data


def get_save_paths(config_obj):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    cross_dir = os.path.join(result_dir, 'results', '10_Step4_cross_tool_validation')
    os.makedirs(cross_dir, exist_ok=True)
    return {
        'json': os.path.join(cross_dir, 'cross_tool_results.json'),
        'csv_spearman': os.path.join(cross_dir, 'cross_tool_spearman.csv'),
        'csv_spearman_p': os.path.join(cross_dir, 'cross_tool_spearman_pvalues.csv'),
        'csv_anomaly': os.path.join(cross_dir, 'anomaly_diagnosis.csv'),
        'csv_complement': os.path.join(cross_dir, 'complementarity_analysis.csv'),
        'fig_spearman': os.path.join(cross_dir, 'fig_cross_tool_spearman.png'),
        'fig_anomaly': os.path.join(cross_dir, 'fig_anomaly_dual_diagnosis.png'),
    }


def main():
    parser = argparse.ArgumentParser(description='Cross-tool validation - Stage 3.2')
    args = parser.parse_args()

    cfg = Config()
    paths = get_save_paths(cfg)

    try:
        df, sep_data, ib_data = load_combined_results(cfg)
    except FileNotFoundError as e:
        print(f"⚠️  {e}")
        return

    print(f"📊 合并数据: {df.shape}, 模型数: {df['model'].nunique()}, 数据集数: {df['dataset'].nunique()}")

    if df.empty:
        return

    variables = [v for v in ['LC', 'H_spec', 'SD', 'ixf', 'ify', 'ib_ratio']
                 if v in df.columns]
    if len(variables) >= 2:
        rho_df, pval_df = compute_spearman_matrix(df, variables)
        save_csv(rho_df, paths['csv_spearman'], float_format='%.4f')
        save_csv(pval_df, paths['csv_spearman_p'], float_format='%.4e')
        plot_spearman_heatmap(rho_df, pval_df, paths['fig_spearman'])

    diag_df = diagnose_all_anomaly_cases(sep_data, ib_data)
    if not diag_df.empty:
        save_csv(diag_df, paths['csv_anomaly'])
        plot_anomaly_diagnosis(diag_df, paths['fig_anomaly'])
        print_summary_table(diag_df,
                            columns=['Outlier case', 'Model', 'LC_mean',
                                     'I(F;Y)_mean', 'IB_ratio_mean'],
                            title="Two-tool diagnosis of outlier cases")

    # Complementarity analysis
    pairs = [('LC', 'H_spec', 'LC (1D low-frequency concentration)', 'H_spec (spectral entropy)'),
             ('ify', 'ib_ratio', 'I(F;Y)', 'IB_ratio')]
    comp_rows = []
    for v1, v2, n1, n2 in pairs:
        if v1 in df.columns and v2 in df.columns:
            valid = df[[v1, v2]].dropna()
            if len(valid) >= 3:
                r, p = stats.spearmanr(valid[v1], valid[v2])
                comp_rows.append({'Variable_1': n1, 'Variable_2': n2,
                                  'Spearman_r': round(r, 4), 'p_value': round(p, 6),
                                  'Complementarity': 'strong complementarity' if abs(r) < 0.5 else 'weak complementarity'})
    if comp_rows:
        comp_df = pd.DataFrame(comp_rows)
        save_csv(comp_df, paths['csv_complement'])

    # Full JSON
    results = {
        'spearman': rho_df.to_dict() if len(variables) >= 2 else {},
        'anomaly': diag_df.to_dict(orient='records') if not diag_df.empty else [],
    }
    save_json(results, paths['json'])

    print("\n✅ 跨工具交叉验证完成")


if __name__ == '__main__':
    main()
