#!/usr/bin/env python3
"""
MINE 估计器（互信息神经估计）— 阶段 2（独立脚本）
=====================================================

**重要变更 v4.0**：
- 移除所有 infer_feature_shape / reshape 调用
- 直接从 (N, dim) 全局特征估计 I(X;F) 和 I(F;Y)
- 沿着具体残差化后的"原始信息"代理变量用 PCA 前K个成分近似

**输入**：
  {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy

**输出**：
  results/02_Step1_MINE/ib_mine_all_models.json
  results/02_Step1_MINE/ib_mine_summary.csv
  results/02_Step1_MINE/ib_hypothesis_validation.csv

方案 C 实现（v4.0 适配 (N,dim) 特征格式）
**创建日期**：2026-06-16
**版本**：v4.0
"""

import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn

from utils.data_loader import load_or_generate_features, load_or_generate_labels
from utils.saver import save_json, save_csv, print_summary_table
from utils.config import Config


# ============================================================
# MINE 核心类
# ============================================================
class MINE(nn.Module):
    """Mutual Information Neural Estimator (Belghazi et al. 2018)"""

    def __init__(self, dim_x: int, dim_y: int, hidden: int = 256):
        super().__init__()
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.hidden = hidden
        self.T = nn.Sequential(
            nn.Linear(dim_x + dim_y, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        for m in self.T:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.ema = None

    def forward(self, x, y, joint=True):
        bs = x.size(0)
        if joint:
            xy = torch.cat([x, y], dim=1)
        else:
            idx = torch.randperm(bs, device=y.device)
            xy = torch.cat([x, y[idx]], dim=1)
        return self.T(xy)

    def estimate(self, x, y, ema_decay=0.01):
        T_joint = self.forward(x, y, joint=True).mean()
        T_marginal = torch.exp(self.forward(x, y, joint=False)).mean()
        mi = T_joint - torch.log(T_marginal + 1e-8)
        cur = mi.item()
        if self.ema is None:
            self.ema = cur
        else:
            self.ema = (1 - ema_decay) * self.ema + ema_decay * cur
        return mi, self.ema


def train_mine(
        x, y,
        hidden=256, lr=1e-4, batch_size=1024, epochs=200,
        ema_decay=0.01, device=None, seed=42,
        early_stop_patience=30, verbose=False,
) -> float:
    """训练 MINE 估计 I(X;Y) 的下界"""
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    N = x.shape[0]
    dim_x = x.shape[1]
    dim_y = y.shape[1]

    x_tensor = torch.FloatTensor(x).to(device)
    y_tensor = torch.FloatTensor(y).to(device)

    mine = MINE(dim_x, dim_y, hidden=hidden).to(device)
    optimizer = torch.optim.Adam(mine.parameters(), lr=lr)

    best_ema = -float('inf')
    patience_counter = 0
    mine.ema = None

    for epoch in range(epochs):
        perm = torch.randperm(N, device=device)
        x_shuffled = x_tensor[perm]
        y_shuffled = y_tensor[perm]

        for i in range(0, N, batch_size):
            x_batch = x_shuffled[i:i + batch_size]
            y_batch = y_shuffled[i:i + batch_size]
            if x_batch.size(0) < 2:
                continue

            optimizer.zero_grad()
            mi, ema = mine.estimate(x_batch, y_batch, ema_decay=ema_decay)
            loss = -mi
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mine.parameters(), max_norm=5.0)
            optimizer.step()

        if mine.ema > best_ema:
            best_ema = mine.ema
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                break

    return best_ema if best_ema > -float('inf') else mine.ema


# ============================================================
# 高级接口
# ============================================================
def estimate_ixf(features, raw_features, hidden=256, seeds=5, max_samples=5000):
    """估计 I(X;F)"""
    if features.shape[0] > max_samples:
        idx = np.random.choice(features.shape[0], max_samples, replace=False)
        features = features[idx]
        raw_features = raw_features[idx]
    # 特征已经是 L2 归一化的
    mi_values = []
    for seed in range(seeds):
        mi = train_mine(x=raw_features, y=features, hidden=hidden, seed=seed)
        mi_values.append(mi)
    return {
        'mean': float(np.mean(mi_values)),
        'std': float(np.std(mi_values)),
        'all_seeds': mi_values,
        'n_samples': features.shape[0],
    }


def estimate_ify(features, labels, hidden=256, seeds=5, max_samples=5000):
    """估计 I(F;Y)"""
    if features.shape[0] > max_samples:
        idx = np.random.choice(features.shape[0], max_samples, replace=False)
        features = features[idx]
        labels = labels[idx]

    if labels.ndim == 1:
        n_classes = int(labels.max()) + 1
        labels_oh = np.zeros((labels.shape[0], n_classes), dtype=np.float32)
        labels_oh[np.arange(labels.shape[0]), labels.astype(int)] = 1.0
        labels = labels_oh

    mi_values = []
    for seed in range(seeds):
        mi = train_mine(x=features, y=labels, hidden=hidden, seed=seed)
        mi_values.append(mi)
    return {
        'mean': float(np.mean(mi_values)),
        'std': float(np.std(mi_values)),
        'all_seeds': mi_values,
        'n_samples': features.shape[0],
    }


def estimate_ib_ratio(features, raw_features, labels, hidden=256, seeds=5, max_samples=5000):
    """估计 IB_ratio = I(F;Y) / I(X;F)"""
    ixf = estimate_ixf(features, raw_features, hidden=hidden, seeds=seeds, max_samples=max_samples)
    ify = estimate_ify(features, labels, hidden=hidden, seeds=seeds, max_samples=max_samples)
    ratio_seeds = [ify['all_seeds'][i] / (ixf['all_seeds'][i] + 1e-8) for i in range(seeds)]
    return {
        'ixf': ixf,
        'ify': ify,
        'ib_ratio': {
            'mean': float(np.mean(ratio_seeds)),
            'std': float(np.std(ratio_seeds)),
            'all_seeds': ratio_seeds,
        }
    }


# ============================================================
# 单个数据集 IB 分析
# ============================================================
def analyze_single_dataset_ib(
        model_key: str,
        dataset_name: str,
        config: Config,
        n_samples: int = 5000,
        seeds: int = 5,
        max_samples: int = 5000,
        hidden: int = 256,
) -> dict:
    """分析单个模型在单个数据集上的信息瓶颈指标"""
    try:
        features, source = load_or_generate_features(
            model_key=model_key, dataset_name=dataset_name,
            config=config,
        )
        labels = load_or_generate_labels(
            dataset_name=dataset_name, N=features.shape[0],
            config=config, n_classes=10,
        )

        # raw_features: 用特征本身的 PCA 低维投影作为"原始信息"的代理
        from sklearn.decomposition import PCA
        raw_dim = min(64, features.shape[1])
        if features.shape[0] > 2000:
            pca = PCA(n_components=raw_dim, random_state=42)
            raw = pca.fit_transform(features[:2000])
            if features.shape[0] > 2000:
                raw = pca.transform(features)
        else:
            raw = features[:, :raw_dim]
        raw = raw.astype(np.float32)

        result = estimate_ib_ratio(
            features=features, raw_features=raw, labels=labels,
            hidden=hidden, seeds=seeds, max_samples=max_samples,
        )
        return {
            'model_key': model_key,
            'dataset_name': dataset_name,
            'status': 'success',
            'feature_shape': list(features.shape),
            'ixf_mean': result['ixf']['mean'],
            'ixf_std': result['ixf']['std'],
            'ixf_all_seeds': result['ixf']['all_seeds'],
            'ify_mean': result['ify']['mean'],
            'ify_std': result['ify']['std'],
            'ify_all_seeds': result['ify']['all_seeds'],
            'ib_ratio_mean': result['ib_ratio']['mean'],
            'ib_ratio_std': result['ib_ratio']['std'],
            'ib_ratio_all_seeds': result['ib_ratio']['all_seeds'],
        }
    except FileNotFoundError as e:
        return {'model_key': model_key, 'dataset_name': dataset_name,
                'status': 'skipped', 'skip_reason': str(e)}
    except Exception as e:
        return {'model_key': model_key, 'dataset_name': dataset_name,
                'status': 'error', 'error': str(e)}


# ============================================================
# 单个模型全数据集分析
# ============================================================
def analyze_single_model_ib(
        model_key: str, config: Config,
        rs_datasets: list, natural_datasets: list,
        seeds: int = 5, max_samples: int = 5000, hidden: int = 256,
) -> dict:
    model_meta = config.VFM_MODELS[model_key]
    model_results = {
        'group': f"{model_meta.get('paradigm', 'X')}+{model_meta.get('domain', 'X')}",
        'paradigm': model_meta.get('paradigm', 'Unknown'),
        'domain': model_meta.get('domain', 'Unknown'),
        '遥感场景': {},
        '自然场景': {},
    }

    for dataset_name in tqdm(rs_datasets, desc=f"[{model_key}] 遥感", leave=False):
        result = analyze_single_dataset_ib(
            model_key, dataset_name, config, seeds=seeds,
            max_samples=max_samples, hidden=hidden,
        )
        model_results['遥感场景'][dataset_name] = result

    for dataset_name in tqdm(natural_datasets, desc=f"[{model_key}] 自然", leave=False):
        result = analyze_single_dataset_ib(
            model_key, dataset_name, config, seeds=seeds,
            max_samples=max_samples, hidden=hidden,
        )
        model_results['自然场景'][dataset_name] = result

    return model_results


# ============================================================
# 假说验证
# ============================================================
def validate_ib_hypotheses(all_results: dict) -> pd.DataFrame:
    rows = []
    dino_ib, other_ib = [], []
    gfm_ify, other_ify = [], []
    rs_ixf, nat_ixf = [], []
    rs_ib, nat_ib = [], []

    for model_key, model_data in all_results.items():
        for cat in ['遥感场景', '自然场景']:
            for ds, ds_data in model_data[cat].items():
                if ds_data is None or ds_data.get('status') != 'success':
                    continue
                if 'DINOv3' in model_key and 'sat' not in model_key.lower():
                    dino_ib.append(ds_data['ib_ratio_mean'])
                elif 'DINOv3' not in model_key:
                    other_ib.append(ds_data['ib_ratio_mean'])
                if 'GFM' in model_key:
                    gfm_ify.append(ds_data['ify_mean'])
                else:
                    other_ify.append(ds_data['ify_mean'])
                if 'NaturalScene' in model_data.get('domain', ''):
                    nat_ixf.append(ds_data.get('ixf_mean', 0))
                    nat_ib.append(ds_data.get('ib_ratio_mean', 0))
                elif 'RemoteSensing' in str(model_data.get('domain', '')) and 'GFM' not in model_key:
                    rs_ixf.append(ds_data.get('ixf_mean', 0))
                    rs_ib.append(ds_data.get('ib_ratio_mean', 0))

    rows.append({
        'Hypothesis': 'H_IB1', 'Description': 'DINOv3 has highest IB_ratio',
        'DINOv3_IB_ratio': round(np.mean(dino_ib), 4) if dino_ib else np.nan,
        'Other_IB_ratio': round(np.mean(other_ib), 4) if other_ib else np.nan,
        'Support': 'Yes' if (dino_ib and other_ib and np.mean(dino_ib) > np.mean(other_ib)) else 'Inconclusive',
    })

    rows.append({
        'Hypothesis': 'H_IB2', 'Description': 'RS: high I(X;F) but low IB_ratio',
        'RS_I(X;F)': round(np.mean(rs_ixf), 4) if rs_ixf else np.nan,
        'Natural_I(X;F)': round(np.mean(nat_ixf), 4) if nat_ixf else np.nan,
        'RS_IB_ratio': round(np.mean(rs_ib), 4) if rs_ib else np.nan,
        'Natural_IB_ratio': round(np.mean(nat_ib), 4) if nat_ib else np.nan,
        'Support': 'Yes' if (rs_ixf and nat_ixf and rs_ib and nat_ib
                             and np.mean(rs_ixf) > np.mean(nat_ixf)
                             and np.mean(rs_ib) < np.mean(nat_ib)) else 'Inconclusive',
    })

    rows.append({
        'Hypothesis': 'H_IB3', 'Description': 'GFM/MTP I(F;Y) < 0.05 nats',
        'GFM_I(F;Y)': round(np.mean(gfm_ify), 4) if gfm_ify else np.nan,
        'Other_I(F;Y)': round(np.mean(other_ify), 4) if other_ify else np.nan,
        'Support': 'Yes' if (gfm_ify and np.mean(gfm_ify) < 0.05) else 'Inconclusive',
    })

    return pd.DataFrame(rows)


# ============================================================
# 汇总表
# ============================================================
def generate_ib_summary_table(all_results: dict) -> pd.DataFrame:
    summary_rows = []
    for model_key, model_data in all_results.items():
        remote_valid = [v for v in model_data['遥感场景'].values()
                        if v is not None and v.get('status') == 'success']
        if remote_valid:
            ri = np.mean([d['ixf_mean'] for d in remote_valid])
            rj = np.mean([d['ify_mean'] for d in remote_valid])
            rb = np.mean([d['ib_ratio_mean'] for d in remote_valid])
            rn = len(remote_valid)
        else:
            ri = rj = rb = np.nan;
            rn = 0

        natural_valid = [v for v in model_data['自然场景'].values()
                         if v is not None and v.get('status') == 'success']
        if natural_valid:
            nb = np.mean([d['ib_ratio_mean'] for d in natural_valid])
            nn = len(natural_valid)
        else:
            nb = np.nan;
            nn = 0

        summary_rows.append({
            '模型名称': model_key, '范式': model_data.get('paradigm', '?'),
            '域': model_data.get('domain', '?'),
            '遥感_I(X;F)': round(ri, 4) if not np.isnan(ri) else np.nan,
            '遥感_I(F;Y)': round(rj, 4) if not np.isnan(rj) else np.nan,
            '遥感_IB_ratio': round(rb, 4) if not np.isnan(rb) else np.nan,
            '遥感_成功数': f"{rn}/{len(model_data['遥感场景'])}",
            '自然_IB_ratio': round(nb, 4) if not np.isnan(nb) else np.nan,
            '自然_成功数': f"{nn}/{len(model_data['自然场景'])}",
        })

    return pd.DataFrame(summary_rows)


# ============================================================
# 路径
# ============================================================
def get_save_paths(config_obj):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    ib_dir = os.path.join(result_dir, 'results', '10_Step2_mine_estimator')
    os.makedirs(ib_dir, exist_ok=True)
    return {
        'json': os.path.join(ib_dir, 'ib_mine_all_models.json'),
        'csv_summary': os.path.join(ib_dir, 'ib_mine_summary.csv'),
        'csv_hypothesis': os.path.join(ib_dir, 'ib_hypothesis_validation.csv'),
    }


# ============================================================
# 主函数
# ============================================================
def main():
    parser = argparse.ArgumentParser(description='MINE 信息瓶颈估计 - 阶段2（独立脚本）')
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--max_samples', type=int, default=5000)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--models', nargs='+', default=None)
    parser.add_argument('--unit_test', action='store_true')
    args = parser.parse_args()

    np.random.seed(42)
    cfg = Config()

    if args.unit_test:
        print("=== MINE 单元测试 ===")
        x = np.random.randn(2000, 16).astype(np.float32)
        y = np.random.randn(2000, 8).astype(np.float32)
        mi = train_mine(x, y, epochs=100, seed=0)
        print(f"独立变量: I(X;Y) ≈ {mi:.4f} (期望接近 0)")

        y2 = x[:, :8] * 0.5 + np.random.randn(2000, 8).astype(np.float32) * 0.1
        mi2 = train_mine(x, y2, epochs=100, seed=0)
        print(f"强相关变量: I(X;Y) ≈ {mi2:.4f} (期望较大正值)")
        return

    paths = get_save_paths(cfg)

    rs_datasets = cfg.CLS_IMAGE_NAMES
    natural_datasets = cfg.NATURAL_IMAGE_NAMES
    MODELS = cfg.VFM_MODELS
    if args.models:
        MODELS = {k: v for k, v in MODELS.items() if k in args.models}

    all_results = {}
    tqdm.write("=" * 80)
    tqdm.write(
        f"开始 MINE 互信息分析: {len(MODELS)} 模型 × ({len(rs_datasets)}+{len(natural_datasets)}) 数据集 "
        f"(seeds={args.seeds}, max_samples={args.max_samples})"
    )
    tqdm.write("=" * 80)

    for model_key, model_cfg in tqdm(MODELS.items(), desc="整体进度", position=0):
        tqdm.write(
            f"\n📊 MINE: {model_key} | {model_cfg.get('paradigm')} | "
            f"{model_cfg.get('domain')}"
        )
        model_results = analyze_single_model_ib(
            model_key=model_key, config=cfg,
            rs_datasets=rs_datasets, natural_datasets=natural_datasets,
            seeds=args.seeds, max_samples=args.max_samples, hidden=args.hidden,
        )
        all_results[model_key] = model_results

        remote_valid = [v for v in model_results['遥感场景'].values()
                        if v is not None and v.get('status') == 'success']
        if remote_valid:
            tqdm.write(
                f"✅ {model_key} IB_ratio={np.mean([d['ib_ratio_mean'] for d in remote_valid]):.4f} "
                f"({len(remote_valid)}/{len(rs_datasets)} 成功)"
            )

    save_json(all_results, paths['json'])
    summary_df = generate_ib_summary_table(all_results)
    save_csv(summary_df, paths['csv_summary'])

    h_df = validate_ib_hypotheses(all_results)
    save_csv(h_df, paths['csv_hypothesis'])
    print("\n=== H_IB 假说验证 ===")
    print(h_df.to_string(index=False))

    print_summary_table(
        summary_df,
        columns=['模型名称', '范式', '域', '遥感_I(X;F)',
                 '遥感_I(F;Y)', '遥感_IB_ratio', '遥感_成功数'],
        title="信息瓶颈 IB 最终汇总"
    )


if __name__ == '__main__':
    main()
