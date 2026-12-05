# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
特征向量频谱结构分析（1D Spectral Energy Profile）— 阶段 1
===============================================================

**核心发现**（来自 00_Step1_VFM_classification_extraction_features.py L187-205）：
- 所有缓存特征均为 (N, dim) 全局向量，经过 L2 归一化
- ViT 模型的 3D 输出 (B,N,D) 已在提取阶段均值池化为 (B,D)
- 因此**不能做 2D 空间 FFT 频谱分析**（patch token 未保存）

**替代方案：1D 特征维度频谱分析**
- 对每个样本的特征向量 f ∈ R^dim 做 1D-FFT
- fft 频域分析揭示特征向量沿维度方向的频率结构
- 三个指标 LC / H_spec / SD 含义不变：
  - LC（Low-freq Concentration）：低频成分在特征向量中的占比
  - H_spec（Spectral Entropy）：特征向量频率分布的均匀度
  - SD（Spectral Divergence）：与均匀分布的 KL 散度

**物理含义（重新解释）**：
- LC 高 → 特征向量具有**平滑的维度结构**（相邻神经元编码相似信息）
- LC 低 → 特征向量维度的**高频变化丰富**（每个维度独立编码不同信息）
- H_spec 高 → 所有频率分量贡献均匀 → **信息分布更分散**
- 这一分析直接测度"特征维度利用率"

**输入**：
  {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy

**输出**：
  results/01_Step1_SEP/sep_spectral_all_models.json
  results/01_Step1_SEP/sep_spectral_summary.csv
  results/01_Step1_SEP/sep_hypothesis_validation.csv
  figures/fig_lc_ranking.png

方案 A 实现（v4.0 适配特征格式）
**创建日期**：2026-06-16
**版本**：v4.0（1D-FFT 替代 2D-FFT）
"""

from result_saver import save_both
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

import matplotlib

from utils.data_loader import load_or_generate_features
from utils.saver import save_json, save_csv, print_summary_table
from utils.config import Config

matplotlib.use('Agg')
import matplotlib.pyplot as plt




# ============================================================
# Core 1D spectrum analysis
# ============================================================
def spectral_1d_fft(
    feature_vector: np.ndarray,
    K: int = 10,
) -> np.ndarray:
    """
    Apply 1D-FFT to a feature vector with radial binning.

    Parameters
    ----------
    feature_vector : np.ndarray
        Feature vector of shape (dim,).
    K : int
        Number of frequency bands.

    Returns
    -------
    p : np.ndarray
        Normalized band-energy distribution of shape (K,).
    """
    dim = len(feature_vector)
    if dim < 4:
        return np.ones(K) / K

    # 1D-FFT
    F = np.fft.fft(feature_vector)
    energy = np.abs(F) ** 2

    # Take the first half (FFT symmetry)
    half = dim // 2 + 1
    energy = energy[:half]
    L = len(energy)

    # Log-spaced binning
    indices = np.arange(L, dtype=float)
    max_idx = float(L - 1)
    if max_idx < 1.0:
        return np.ones(K) / K

    bins = np.logspace(np.log10(1.0), np.log10(max_idx + 1.0), K + 1)
    bins[0] = 0.0

    p = np.zeros(K)
    for k in range(K):
        mask = (indices >= bins[k]) & (indices < bins[k + 1])
        if mask.sum() > 0:
            p[k] = energy[mask].mean()

    total = p.sum()
    if total < 1e-12:
        return np.ones(K) / K
    return p / total


def spectral_metrics(p: np.ndarray, n_low: int = 3):
    """
    Compute three spectral metrics.

    Returns
    -------
    LC : float
        Low-frequency concentration.
    H_spec : float
        Spectral entropy normalized by K.
    SD : float
        Spectral divergence (KL to uniform).
    """
    K = len(p)
    LC = float(p[:n_low].sum())
    p_safe = np.clip(p, 1e-12, 1.0)
    H_spec = float(-np.sum(p_safe * np.log(p_safe)) / np.log(K))
    p_uniform = np.ones(K) / K
    SD = float(np.sum(p_safe * np.log(p_safe / p_uniform)))
    return LC, H_spec, SD


def compute_spectral_for_dataset(
    features: np.ndarray,
    K: int = 10,
    max_samples: int = 1000,
    n_low: int = 3,
) -> dict:
    """
    Run 1D spectrum analysis on an (N, dim) feature matrix.

    Parameters
    ----------
    features : np.ndarray
        Global feature vectors of shape (N, dim).

    Returns
    -------
    result : dict
        Contains LC, H_spec, SD and p_mean.
    """
    N = features.shape[0]
    if N > max_samples:
        idx = np.random.choice(N, max_samples, replace=False)
        features = features[idx]
        N = features.shape[0]

    dim = features.shape[1]
    p_all = np.zeros((N, K))
    for n in range(N):
        p_all[n] = spectral_1d_fft(features[n], K=K)

    p_mean = p_all.mean(axis=0)
    p_mean = p_mean / p_mean.sum()
    LC, H_spec, SD = spectral_metrics(p_mean, n_low=n_low)

    return {
        'LC': LC,
        'H_spec': H_spec,
        'SD': SD,
        'p_mean': p_mean.tolist(),
        'K': K,
        'N_samples': N,
        'feature_dim': dim,
    }


# ============================================================
# Spectrum analysis for a single dataset
# ============================================================
def analyze_single_dataset_sep(
    model_key: str,
    dataset_name: str,
    config: Config,
    K: int = 10,
    max_samples: int = 1000,
) -> dict:
    """
    Analyze 1D spectrum metrics for one model on one dataset.
    Interface matches analyze_single_dataset in 04_Step2.
    """
    try:
        features, source = load_or_generate_features(
            model_key=model_key,
            dataset_name=dataset_name,
            config=config,
        )
        result = compute_spectral_for_dataset(
            features, K=K, max_samples=max_samples
        )
        return {
            'model_key': model_key,
            'dataset_name': dataset_name,
            'status': 'success',
            'data_source': source,
            'feature_shape': list(features.shape),
            'LC': result['LC'],
            'H_spec': result['H_spec'],
            'SD': result['SD'],
            'p_mean': result['p_mean'],
            'feature_dim': result['feature_dim'],
            'N_samples': result['N_samples'],
        }
    except FileNotFoundError as e:
        return {
            'model_key': model_key,
            'dataset_name': dataset_name,
            'status': 'skipped',
            'skip_reason': str(e),
            'LC': None, 'H_spec': None, 'SD': None, 'p_mean': None,
        }
    except Exception as e:
        return {
            'model_key': model_key,
            'dataset_name': dataset_name,
            'status': 'error',
            'skip_reason': str(e),
            'LC': None, 'H_spec': None, 'SD': None, 'p_mean': None,
        }


# ============================================================
# Analysis of a single model over all datasets
# ============================================================
def analyze_single_model_sep(
    model_key: str,
    config: Config,
    rs_datasets: list,
    natural_datasets: list,
    K: int = 10,
    max_samples: int = 1000,
) -> dict:
    """Analyze the spectrum of one model over all selected datasets."""
    model_meta = config.VFM_MODELS.get(model_key, {})
    model_results = {
        'group': model_meta.get('paradigm', 'Unknown') + '+' + model_meta.get('domain', 'Unknown'),
        'paradigm': model_meta.get('paradigm', 'Unknown'),
        'domain': model_meta.get('domain', 'Unknown'),
        'attention_pattern': model_meta.get('attention_pattern', 'none'),
        'use_global_features': model_meta.get('use_global_features', True),
        'Remote-sensing scenes': {},
        'Natural scenes': {},
    }

    for dataset_name in tqdm(rs_datasets, desc=f"[{model_key}] 遥感", leave=False):
        result = analyze_single_dataset_sep(
            model_key, dataset_name, config, K=K, max_samples=max_samples
        )
        model_results['Remote-sensing scenes'][dataset_name] = result
        if result['status'] != 'success':
            tqdm.write(f"⚠️  [{model_key}] {dataset_name}: {result.get('skip_reason', 'unknown')}")

    for dataset_name in tqdm(natural_datasets, desc=f"[{model_key}] 自然", leave=False):
        result = analyze_single_dataset_sep(
            model_key, dataset_name, config, K=K, max_samples=max_samples
        )
        model_results['Natural scenes'][dataset_name] = result

    return model_results


# ============================================================
# Hypothesis checks (1D spectrum version)
# ============================================================
def validate_hypotheses_from_results(all_results: dict) -> pd.DataFrame:
    rows = []
    group_metric = {}

    for model_key, model_data in all_results.items():
        group = f"{model_data.get('paradigm', 'X')}+{model_data.get('domain', 'X')}"
        if group not in group_metric:
            group_metric[group] = {'LC': [], 'H_spec': [], 'SD': []}
        for cat in ['Remote-sensing scenes', 'Natural scenes']:
            for ds, ds_data in model_data[cat].items():
                if ds_data is not None and ds_data.get('LC') is not None:
                    group_metric[group]['LC'].append(ds_data['LC'])
                    group_metric[group]['H_spec'].append(ds_data['H_spec'])
                    group_metric[group]['SD'].append(ds_data['SD'])

    group_mean = {
        g: {k: float(np.mean(v)) if v else np.nan for k, v in metrics.items()}
        for g, metrics in group_metric.items()
    }

    # H_LF1: SS-Disc+Natural has the highest H_spec
    ss_nat = group_mean.get('SS-Discriminative+NaturalScene', {})
    other_h = np.nanmean([group_mean[g]['H_spec'] for g in group_mean
                          if g != 'SS-Discriminative+NaturalScene'
                          and not np.isnan(group_mean[g].get('H_spec', np.nan))])
    h_lf1 = 'Yes' if (not np.isnan(ss_nat.get('H_spec', np.nan))
                       and not np.isnan(other_h)
                       and ss_nat.get('H_spec', 0) > other_h) else 'Inconclusive'
    rows.append({
        'Hypothesis': 'H_LF1',
        'Description': 'SS-Disc+Natural has highest H_spec (best dimensional utilization)',
        'SS_Disc_Nat_H_spec': round(ss_nat.get('H_spec', np.nan), 4),
        'Other_Groups_H_spec': round(other_h, 4),
        'Support': h_lf1,
    })

    # H_LF2: RS-pretrained models have higher LC
    rs_groups = [g for g in group_mean if 'RemoteSensing' in g and 'GFM' not in g]
    nat_groups = [g for g in group_mean if 'NaturalScene' in g]
    rs_lc_mean = np.nanmean([group_mean[g]['LC'] for g in rs_groups]) if rs_groups else np.nan
    nat_lc_mean = np.nanmean([group_mean[g]['LC'] for g in nat_groups]) if nat_groups else np.nan
    diff = rs_lc_mean - nat_lc_mean if (not np.isnan(rs_lc_mean) and not np.isnan(nat_lc_mean)) else np.nan
    rows.append({
        'Hypothesis': 'H_LF2',
        'Description': 'RS pretrained models have higher LC (smoother feature vectors)',
        'RS_LC_mean': round(rs_lc_mean, 4),
        'Natural_LC_mean': round(nat_lc_mean, 4),
        'Diff': round(diff, 4) if not np.isnan(diff) else np.nan,
        'Support': 'Yes' if (not np.isnan(diff) and diff > 0.05) else 'Inconclusive',
    })

    # H_LF3: GFM/MTP have the lowest H_spec
    gfm_groups = [g for g in group_mean if 'GFM' in g or 'RemoteSensing' in g]
    gfm_h = np.nanmean([group_mean[g]['H_spec'] for g in gfm_groups]) if gfm_groups else np.nan
    other_h2 = np.nanmean([group_mean[g]['H_spec'] for g in group_mean
                           if g not in gfm_groups and not np.isnan(group_mean[g].get('H_spec', np.nan))])
    rows.append({
        'Hypothesis': 'H_LF3',
        'Description': 'GFM/MTP has lowest H_spec (feature collapse)',
        'GFM_H_spec': round(gfm_h, 4),
        'Other_H_spec': round(other_h2, 4),
        'Support': 'Yes' if (not np.isnan(gfm_h) and not np.isnan(other_h2) and gfm_h < other_h2) else 'Inconclusive',
    })

    return pd.DataFrame(rows)


# ============================================================
# Summary table
# ============================================================
def generate_sep_summary_table(all_results: dict) -> pd.DataFrame:
    summary_rows = []
    for model_key, model_data in all_results.items():
        remote_valid = [v for v in model_data['Remote-sensing scenes'].values()
                        if v is not None and v.get('LC') is not None]
        if remote_valid:
            remote_avg_LC = np.mean([d['LC'] for d in remote_valid])
            remote_avg_H = np.mean([d['H_spec'] for d in remote_valid])
            remote_avg_SD = np.mean([d['SD'] for d in remote_valid])
            remote_n = len(remote_valid)
        else:
            remote_avg_LC = remote_avg_H = remote_avg_SD = np.nan
            remote_n = 0

        natural_valid = [v for v in model_data['Natural scenes'].values()
                         if v is not None and v.get('LC') is not None]
        if natural_valid:
            natural_avg_LC = np.mean([d['LC'] for d in natural_valid])
            natural_avg_H = np.mean([d['H_spec'] for d in natural_valid])
            natural_avg_SD = np.mean([d['SD'] for d in natural_valid])
            natural_n = len(natural_valid)
        else:
            natural_avg_LC = natural_avg_H = natural_avg_SD = np.nan
            natural_n = 0

        summary_rows.append({
            'Model': model_key,
            'Paradigm': model_data.get('paradigm', 'Unknown'),
            'Domain': model_data.get('domain', 'Unknown'),
            '遥感_平均LC': round(remote_avg_LC, 4) if not np.isnan(remote_avg_LC) else np.nan,
            '遥感_平均H_spec': round(remote_avg_H, 4) if not np.isnan(remote_avg_H) else np.nan,
            '遥感_平均SD': round(remote_avg_SD, 4) if not np.isnan(remote_avg_SD) else np.nan,
            '遥感_成功数': f"{remote_n}/{len(model_data['Remote-sensing scenes'])}",
            '自然_平均LC': round(natural_avg_LC, 4) if not np.isnan(natural_avg_LC) else np.nan,
            '自然_平均H_spec': round(natural_avg_H, 4) if not np.isnan(natural_avg_H) else np.nan,
            '自然_成功数': f"{natural_n}/{len(model_data['Natural scenes'])}",
            'LC difference (RS - natural)': (
                round(remote_avg_LC - natural_avg_LC, 4)
                if (not np.isnan(remote_avg_LC) and not np.isnan(natural_avg_LC))
                else np.nan
            ),
        })

    return pd.DataFrame(summary_rows)


# ============================================================
# Visualization
# ============================================================
def plot_lc_ranking(summary_df: pd.DataFrame, save_path: str, top_n: int = 20):
    valid = summary_df[summary_df['遥感_平均LC'].notna()].copy()
    if valid.empty:
        return

    df_sorted = valid.sort_values('遥感_平均LC', ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(10, 8))

    def _color(name):
        if 'GFM' in name or 'MTP' in name:
            return 'red'
        if 'Sentinel2' in name or 'Aerial' in name:
            return 'orange'
        return 'steelblue'

    colors = [_color(m) for m in df_sorted['Model']]
    ax.barh(range(len(df_sorted)), df_sorted['遥感_平均LC'], color=colors, alpha=0.8)
    ax.set_yticks(range(len(df_sorted)))
    ax.set_yticklabels(df_sorted['Model'], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Low-Frequency Concentration (LC, 1D Feature Spectrum)', fontsize=11)
    ax.set_title(f'1D Feature Spectral LC Ranking (Top {top_n})',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')
    ax.axvline(0.30, color='green', linestyle='--', alpha=0.5, label='LC=0.30 (balanced)')
    ax.axvline(0.70, color='red', linestyle='--', alpha=0.5, label='LC=0.70 (excessive smoothing)')
    ax.legend(loc='lower right', fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_both(plt, save_path, dpi=600, bbox_inches='tight')
    plt.close()
    print(f"🖼️  LC ranking 图已保存至: {save_path}")


# ============================================================
# Paths
# ============================================================
def get_save_paths(config_obj):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    sep_dir = os.path.join(result_dir, 'results', '10_Step1_sep_spectral_analysis')
    fig_dir = os.path.join(result_dir, 'results', '10_Step1_sep_spectral_analysis')
    os.makedirs(sep_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    return {
        'json': os.path.join(sep_dir, 'sep_spectral_all_models.json'),
        'csv_summary': os.path.join(sep_dir, 'sep_spectral_summary.csv'),
        'csv_hypothesis': os.path.join(sep_dir, 'sep_hypothesis_validation.csv'),
        'fig_lc': os.path.join(fig_dir, 'fig_lc_ranking.png'),
    }


# ============================================================
# Main function
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description='1D spectral structure analysis - Stage 1'
    )
    parser.add_argument('--K', type=int, default=10, help='Number of frequency bands')
    parser.add_argument('--max_samples', type=int, default=1000, help='Maximum samples per dataset')
    parser.add_argument('--models', nargs='+', default=None, help='Selected model subset')
    args = parser.parse_args()

    np.random.seed(42)
    cfg = Config()

    rs_datasets = cfg.CLS_IMAGE_NAMES
    natural_datasets = cfg.NATURAL_IMAGE_NAMES
    MODELS = cfg.VFM_MODELS
    if args.models:
        MODELS = {k: v for k, v in MODELS.items() if k in args.models}

    paths = get_save_paths(cfg)
    all_results = {}

    tqdm.write("=" * 80)
    tqdm.write(
        f"开始 1D 频谱分析: {len(MODELS)} 模型 × ({len(rs_datasets)} 遥感 + {len(natural_datasets)} 自然) "
        f"(K={args.K}, max_samples={args.max_samples})"
    )
    tqdm.write("Note: all features are (N, dim) global vectors analyzed with 1D-FFT.")
    tqdm.write("=" * 80)

    for model_key, model_cfg in tqdm(MODELS.items(), desc="Overall progress", position=0):
        tqdm.write(
            f"\n📊 分析: {model_key} | {model_cfg.get('paradigm')} | "
            f"{model_cfg.get('domain')}"
        )
        model_results = analyze_single_model_sep(
            model_key=model_key, config=cfg,
            rs_datasets=rs_datasets, natural_datasets=natural_datasets,
            K=args.K, max_samples=args.max_samples,
        )
        all_results[model_key] = model_results

        remote_valid = [v for v in model_results['Remote-sensing scenes'].values()
                        if v is not None and v.get('LC') is not None]
        if remote_valid:
            tqdm.write(
                f"✅ {model_key} LC={np.mean([d['LC'] for d in remote_valid]):.4f} "
                f"H_spec={np.mean([d['H_spec'] for d in remote_valid]):.4f} "
                f"({len(remote_valid)}/{len(rs_datasets)} 成功)"
            )

    save_json(all_results, paths['json'])
    summary_df = generate_sep_summary_table(all_results)
    save_csv(summary_df, paths['csv_summary'])
    h_df = validate_hypotheses_from_results(all_results)
    save_csv(h_df, paths['csv_hypothesis'])

    print("\n=== H_LF 假说验证（1D特征频谱版）===")
    print(h_df.to_string(index=False))

    plot_lc_ranking(summary_df, paths['fig_lc'], top_n=20)
    print_summary_table(
        summary_df,
        columns=['Model', 'Paradigm', 'Domain', '遥感_平均LC',
                 '遥感_平均H_spec', '遥感_成功数', 'LC difference (RS - natural)'],
        title="Final summary of 1D spectral analysis"
    )


if __name__ == '__main__':
    main()
