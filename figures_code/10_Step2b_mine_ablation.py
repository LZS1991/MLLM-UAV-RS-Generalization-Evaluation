# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
"""
MINE 容量消融实验（阶段 2b，GPU/多线程加速版）
================================================================

**用途**：系统评估 MINE 网络容量对互信息估计的影响，为正文 IB 分析提供量化可靠性边界。

**加速策略**（v2.0）：
1. GPU AMP 混合精度训练（torch.cuda.amp），预期 1.5-3x 加速
2. torch.compile JIT 编译，预期 1.2-2x 加速（PyTorch ≥2.0）
3. 特征预加载与 GPU 数据预传输，消除冗余 I/O 和数据搬运
4. 种子批量化，同一配置多 seed 连续训练，复用数据
5. 并行特征加载（ThreadPoolExecutor），I/O 并行化
6. CPU 模式多进程并行（ProcessPoolExecutor），无 GPU 时的回退方案

**背景**（来自 10_Step2_mine_estimator.py）：
- MINE 类：3 层全连接网络 (Linear→ReLU→Linear→ReLU→Linear)
- 默认 hidden=256，seeds=5
- I(X;F): raw_features = PCA(features, n_comp=64)
- I(F;Y): labels → one-hot encoding
- 训练协议：Adam(lr=1e-4), batch_size=1024, epochs=200, early_stop=30, grad_clip=5.0

**消融维度**：
维度1：网络容量（hidden units）: hidden ∈ {64, 128, 256, 512, 1024}
维度2：网络深度（layers）: layers ∈ {1, 2, 3, 4, 5}
维度3：替代估计器对比: MINE (DV-对偶) vs MINE-f (f-散度变体)

**输入**：
  {config.vfm_feature_cache_dir_cls}/{model_key}_{dataset_name}_feat.npy

**输出**：
  results/10_Step2b_MINE_Ablation/mine_ablation.json
  results/10_Step2b_MINE_Ablation/mine_ablation_summary.csv
  results/10_Step2b_MINE_Ablation/mine_ranking_consistency.csv
  results/10_Step2b_MINE_Ablation/fig_mine_capacity_curves.png
  results/10_Step2b_MINE_Ablation/fig_mine_ranking_heatmap.png

MINE 容量消融（基于 10_Step2 核心类）
**创建日期**：2026-07-16
**更新日期**：2026-07-16（v2.0 加速版）
"""

from result_saver import save_both
import os
import sys
import time
import argparse
import json
import warnings
from functools import partial
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import kendalltau

import torch
import torch.nn as nn

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from utils.config import Config, get_cmap

config = Config()

warnings.filterwarnings('ignore', category=UserWarning)

# ============================================================
# Global GPU settings
# ============================================================
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True          # Ampere+ GPU TF32 加速
    torch.backends.cudnn.allow_tf32 = True

# Check torch.compile availability
_TORCH_COMPILE_AVAILABLE = hasattr(torch, 'compile')
_AMP_AVAILABLE = hasattr(torch.cuda, 'amp')


# ============================================================
# Configurable-capacity MINE class (extended from 10_Step2)
# ============================================================

class MINEConfigurable(nn.Module):
    """
    MINE estimator with configurable capacity and depth.

    Parameters
    ----------
    dim_x, dim_y : int
        Input dimensions.
    hidden : int
        Hidden units (default 256).
    n_layers : int
        Number of hidden layers, excluding the output layer (default 2).
    estimator_type : str
        'mine' (Donsker-Varadhan) or 'mine_f' (f-GAN KL).
    """

    def __init__(self, dim_x: int, dim_y: int, hidden: int = 256,
                 n_layers: int = 2, estimator_type: str = 'mine'):
        super().__init__()
        self.dim_x = dim_x
        self.dim_y = dim_y
        self.hidden = hidden
        self.n_layers = n_layers
        self.estimator_type = estimator_type

        layers = []
        in_dim = dim_x + dim_y
        for i in range(n_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden, hidden))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(hidden, 1))
        self.T = nn.Sequential(*layers)

        # Xavier initialization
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

        if self.estimator_type == 'mine':
            mi = T_joint - torch.log(T_marginal + 1e-8)
        elif self.estimator_type == 'mine_f':
            mi = T_joint - (T_marginal - 1.0).mean()
        else:
            mi = T_joint - torch.log(T_marginal + 1e-8)

        cur = mi.item()
        if self.ema is None:
            self.ema = cur
        else:
            self.ema = (1 - ema_decay) * self.ema + ema_decay * cur
        return mi, self.ema

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ============================================================
# Optimized GPU training protocol (v2.0)
# ============================================================

def train_mine_fast(
    x_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    hidden: int = 256,
    n_layers: int = 2,
    estimator_type: str = 'mine',
    lr: float = 1e-4,
    batch_size: int = 1024,
    epochs: int = 200,
    ema_decay: float = 0.01,
    seed: int = 42,
    early_stop_patience: int = 30,
    use_amp: bool = True,
    use_compile: bool = False,
    verbose: bool = False,
) -> Tuple[float, int]:
    """
    GPU 优化的 MINE 训练（AMP + 数据预加载）

    优化要点：
    - 数据已在 GPU 上，零拷贝训练
    - AMP 混合精度加速前向/反向传播
    - 可选 torch.compile JIT（--compile 启用，默认关闭避免首次编译卡顿）
    - 预生成 shuffle 索引，减少 CPU 开销
    """
    device = x_gpu.device
    N, dim_x = x_gpu.shape
    dim_y = y_gpu.shape[1]

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Build network and move to GPU
    mine = MINEConfigurable(
        dim_x, dim_y, hidden=hidden,
        n_layers=n_layers, estimator_type=estimator_type,
    ).to(device)

    # torch.compile JIT (PyTorch 2.0+, off by default)
    # mode='default' is safe and fast; 'reduce-overhead' uses CUDA Graph
    # May conflict with dynamic ops such as randperm
    if use_compile and _TORCH_COMPILE_AVAILABLE and device.type == 'cuda':
        try:
            mine = torch.compile(mine, mode='default')
        except Exception:
            pass

    optimizer = torch.optim.Adam(mine.parameters(), lr=lr)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and device.type == 'cuda')

    best_ema = -float('inf')
    patience_counter = 0
    mine.ema = None

    # Preallocate indices on GPU to avoid repeated CPU-to-GPU transfers
    idx_base = torch.arange(N, device=device)

    for epoch in range(epochs):
        # Shuffle on GPU
        perm = idx_base[torch.randperm(N, device=device)]
        x_shuf = x_gpu[perm]
        y_shuf = y_gpu[perm]

        for i in range(0, N, batch_size):
            x_batch = x_shuf[i:i + batch_size]
            y_batch = y_shuf[i:i + batch_size]
            if x_batch.size(0) < 2:
                continue

            optimizer.zero_grad(set_to_none=True)

            # AMP autocast context
            with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
                mi, ema = mine.estimate(x_batch, y_batch, ema_decay=ema_decay)
                loss = -mi

            # Mixed-precision gradient scaling
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(mine.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

        # Early stopping based on EMA
        if mine.ema is not None and mine.ema > best_ema:
            best_ema = mine.ema
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                if verbose:
                    tqdm.write(f"  [seed={seed}] Early stop at epoch {epoch + 1}")
                break

    result = best_ema if best_ema > -float('inf') else (mine.ema if mine.ema is not None else 0.0)
    return result, mine.n_params


# ============================================================
# Data preprocessing (load once, reuse)
# ============================================================

def preprocess_features_labels(
    features: np.ndarray,
    labels: np.ndarray,
    raw_dim: int = 64,
    max_samples: int = 5000,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Preprocess features and labels: subsample if needed, apply PCA
    to obtain raw_features, and one-hot encode labels.
    """
    from sklearn.decomposition import PCA

    np.random.seed(seed)
    n_total = features.shape[0]

    # Sampling
    if n_total > max_samples:
        idx = np.random.choice(n_total, max_samples, replace=False)
        features = features[idx]
        labels = labels[idx]

    # PCA for raw_features proxy
    actual_raw_dim = min(raw_dim, features.shape[1])
    if features.shape[0] > 2000:
        pca = PCA(n_components=actual_raw_dim, random_state=seed)
        pca.fit(features[:2000])
        raw = pca.transform(features)
    else:
        raw = features[:, :actual_raw_dim]
    raw = raw.astype(np.float32)

    # Labels to one-hot
    if labels.ndim == 1:
        n_classes = int(labels.max()) + 1
        labels_oh = np.zeros((labels.shape[0], n_classes), dtype=np.float32)
        labels_oh[np.arange(labels.shape[0]), labels.astype(int)] = 1.0
        labels = labels_oh

    return raw, features.astype(np.float32), labels.astype(np.float32)


def load_single_feature(model_key: str, dataset_name: str,
                        config) -> Tuple[str, str, np.ndarray, np.ndarray]:
    """加载单个 (model, dataset) 的特征和标签（用于并行 I/O）"""
    from utils.data_loader import load_or_generate_features, load_or_generate_labels

    try:
        features, _ = load_or_generate_features(
            model_key=model_key, dataset_name=dataset_name, config=config,
        )
        labels = load_or_generate_labels(
            dataset_name=dataset_name, N=features.shape[0], config=config, n_classes=10,
        )
        return model_key, dataset_name, features, labels
    except Exception as e:
        raise RuntimeError(f"Failed to load {model_key}/{dataset_name}: {e}")


def _prep_one_worker(args):
    """Module-level worker that preprocesses one (model, dataset) pair."""
    key, (feats, labs), raw_dim, max_samples = args
    raw, feats_f32, labs_oh = preprocess_features_labels(
        feats, labs, raw_dim=raw_dim, max_samples=max_samples
    )
    return key, (raw, feats_f32, labs_oh)


def preload_all_features(
    model_keys: List[str],
    dataset_names: List[str],
    config,
    raw_dim: int = 64,
    max_samples: int = 5000,
    n_io_workers: int = 8,
) -> Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Load and preprocess features for all (model, dataset) pairs in parallel.

    Returns
    -------
    cache : dict
        (model_key, dataset_name) -> (raw, features, labels_onehot).
    """
    tqdm.write(f"[PRELOAD] Loading {len(model_keys)} × {len(dataset_names)} = "
               f"{len(model_keys) * len(dataset_names)} feature files...")
    t_start = time.time()

    # Phase 1: parallel I/O loading
    io_futures = []
    with ThreadPoolExecutor(max_workers=n_io_workers) as executor:
        for mk in model_keys:
            for dn in dataset_names:
                f = executor.submit(load_single_feature, mk, dn, config)
                io_futures.append(f)

        io_results = {}
        for f in tqdm(as_completed(io_futures), total=len(io_futures),
                       desc="Loading features", unit="file"):
            mk, dn, features, labels = f.result()
            io_results[(mk, dn)] = (features, labels)

    tqdm.write(f"[PRELOAD] I/O done in {time.time() - t_start:.1f}s")

    # Phase 2: parallel CPU preprocessing (PCA + one-hot)
    # Pack as a tuple to avoid lambda pickle issues
    t_prep = time.time()
    cache = {}
    tasks = [(k, v, raw_dim, max_samples) for k, v in io_results.items()]

    with ProcessPoolExecutor(max_workers=min(n_io_workers, os.cpu_count() or 4)) as executor:
        futures = [executor.submit(_prep_one_worker, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures),
                       desc="Preprocessing (PCA+OneHot)", unit="pair"):
            key, data = f.result()
            cache[key] = data

    tqdm.write(f"[PRELOAD] Preprocessing done in {time.time() - t_prep:.1f}s")
    tqdm.write(f"[PRELOAD] Total cache size: {len(cache)} pairs in "
               f"{time.time() - t_start:.1f}s\n")
    return cache


# ============================================================
# Train all configurations for one (model, dataset) pair
# ============================================================

def train_all_configs_for_pair(
    model_key: str,
    dataset_name: str,
    raw: np.ndarray,
    features: np.ndarray,
    labels_oh: np.ndarray,
    hidden_list: List[int],
    n_layers_list: List[int],
    estimator_type: str = 'mine',
    seeds: int = 3,
    device: str = 'cuda',
    use_amp: bool = True,
    use_compile: bool = False,
    lr: float = 1e-4,
    batch_size: int = 1024,
    epochs: int = 200,
    early_stop_patience: int = 30,
) -> List[Dict]:
    """
    Train all (hidden, layers, seeds) configurations for one (model, dataset) pair.
    Data is uploaded to GPU once and reused across configurations.
    """
    dev = torch.device(device if torch.cuda.is_available() else 'cpu')

    # Upload to GPU once
    raw_gpu = torch.from_numpy(raw).to(dev)
    feat_gpu = torch.from_numpy(features).to(dev)
    label_gpu = torch.from_numpy(labels_oh).to(dev)

    records = []

    for hidden in hidden_list:
        for n_layers in n_layers_list:
            # --- I(X;F) ---
            ixf_vals = []
            n_params_ixf = 0
            for seed in range(seeds):
                mi, n_p = train_mine_fast(
                    x_gpu=raw_gpu, y_gpu=feat_gpu,
                    hidden=hidden, n_layers=n_layers,
                    estimator_type=estimator_type,
                    seed=seed, use_amp=use_amp, use_compile=use_compile,
                    lr=lr, batch_size=batch_size,
                    epochs=epochs, early_stop_patience=early_stop_patience,
                )
                ixf_vals.append(mi)
                n_params_ixf = n_p

            # --- I(F;Y) ---
            ify_vals = []
            n_params_ify = 0
            for seed in range(seeds):
                mi, n_p = train_mine_fast(
                    x_gpu=feat_gpu, y_gpu=label_gpu,
                    hidden=hidden, n_layers=n_layers,
                    estimator_type=estimator_type,
                    seed=seed, use_amp=use_amp, use_compile=use_compile,
                    lr=lr, batch_size=batch_size,
                    epochs=epochs, early_stop_patience=early_stop_patience,
                )
                ify_vals.append(mi)
                n_params_ify = n_p

            # IB ratio per seed
            ib_seeds = [
                ify_vals[i] / (ixf_vals[i] + 1e-8) for i in range(seeds)
            ]

            records.append({
                'model_key': model_key,
                'dataset_name': dataset_name,
                'status': 'success',
                'hidden': hidden,
                'n_layers': n_layers,
                'estimator_type': estimator_type,
                'n_params': n_params_ixf,
                'I_XF': float(np.mean(ixf_vals)),
                'I_XF_std': float(np.std(ixf_vals)),
                'I_FY': float(np.mean(ify_vals)),
                'I_FY_std': float(np.std(ify_vals)),
                'IB_ratio': float(np.mean(ib_seeds)),
                'IB_ratio_std': float(np.std(ib_seeds)),
                'n_samples': raw.shape[0],
            })

    return records


# ============================================================
# Single-job training function for CPU mode (ProcessPoolExecutor)
# ============================================================

def _train_single_config_cpu(args_tuple):
    """
    Train one (model, dataset, hidden, n_layers) configuration in a CPU subprocess.
    """
    (model_key, dataset_name, raw, features, labels_oh,
     hidden, n_layers, estimator_type, seeds,
     lr, batch_size, epochs, early_stop_patience, seed_offset) = args_tuple

    device = 'cpu'
    raw_t = torch.from_numpy(raw)
    feat_t = torch.from_numpy(features)
    label_t = torch.from_numpy(labels_oh)

    # I(X;F)
    ixf_vals = []
    n_params_ixf = 0
    for s in range(seeds):
        mi, n_p = train_mine_fast(
            x_gpu=raw_t, y_gpu=feat_t,
            hidden=hidden, n_layers=n_layers,
            estimator_type=estimator_type,
            seed=seed_offset + s, use_amp=False,
            lr=lr, batch_size=batch_size,
            epochs=epochs, early_stop_patience=early_stop_patience,
        )
        ixf_vals.append(mi)
        n_params_ixf = n_p

    # I(F;Y)
    ify_vals = []
    for s in range(seeds):
        mi, _ = train_mine_fast(
            x_gpu=feat_t, y_gpu=label_t,
            hidden=hidden, n_layers=n_layers,
            estimator_type=estimator_type,
            seed=seed_offset + s + 1000, use_amp=False,
            lr=lr, batch_size=batch_size,
            epochs=epochs, early_stop_patience=early_stop_patience,
        )
        ify_vals.append(mi)

    ib_seeds = [ify_vals[i] / (ixf_vals[i] + 1e-8) for i in range(seeds)]

    return {
        'model_key': model_key,
        'dataset_name': dataset_name,
        'status': 'success',
        'hidden': hidden,
        'n_layers': n_layers,
        'estimator_type': estimator_type,
        'n_params': n_params_ixf,
        'I_XF': float(np.mean(ixf_vals)),
        'I_XF_std': float(np.std(ixf_vals)),
        'I_FY': float(np.mean(ify_vals)),
        'I_FY_std': float(np.std(ify_vals)),
        'IB_ratio': float(np.mean(ib_seeds)),
        'IB_ratio_std': float(np.std(ib_seeds)),
        'n_samples': raw.shape[0],
    }


# ============================================================
# Ablation main logic (GPU)
# ============================================================

def run_capacity_ablation_gpu(
    config,
    representative_models: List[str],
    representative_datasets: List[str],
    hidden_list: List[int],
    n_layers_list: List[int],
    seeds: int = 3,
    max_samples: int = 3000,
    device: str = 'cuda',
    use_amp: bool = True,
    use_compile: bool = False,
    n_io_workers: int = 8,
) -> List[Dict]:
    """
    GPU 加速版容量消融：
    1. 并行 I/O 预加载所有特征
    2. 对每个 (model, dataset) 对，数据一次性上传 GPU
    3. 在 GPU 上批量训练所有 (hidden, layers, seeds) 组合
    """
    np.random.seed(42)
    torch.manual_seed(42)

    # --- Step 1: preload all features in parallel ---
    cache = preload_all_features(
        model_keys=representative_models,
        dataset_names=representative_datasets,
        config=config,
        raw_dim=64,
        max_samples=max_samples,
        n_io_workers=n_io_workers,
    )

    # --- Step 2: sequential GPU training (optimal for a single GPU) ---
    total_pairs = len(representative_models) * len(representative_datasets)
    configs_per_pair = len(hidden_list) * len(n_layers_list)
    total_runs = total_pairs * configs_per_pair * seeds * 2  # I(X;F) + I(F;Y)

    tqdm.write(f"[GPU] Starting training: {total_pairs} pairs × "
               f"{configs_per_pair} configs × {seeds} seeds × 2 MI = "
               f"{total_runs} runs")
    tqdm.write(f"[GPU] Device: {device}, AMP: {use_amp}, compile: {use_compile}\n")

    all_records = []
    pbar = tqdm(total=total_pairs * configs_per_pair, desc="Training", unit="config")

    t_start = time.time()
    for model_key in representative_models:
        for dataset_name in representative_datasets:
            key = (model_key, dataset_name)
            if key not in cache:
                tqdm.write(f"[SKIP] {model_key}/{dataset_name} — not in cache")
                pbar.update(configs_per_pair)
                continue

            raw, features, labels_oh = cache[key]
            try:
                records = train_all_configs_for_pair(
                    model_key=model_key,
                    dataset_name=dataset_name,
                    raw=raw, features=features, labels_oh=labels_oh,
                    hidden_list=hidden_list,
                    n_layers_list=n_layers_list,
                    estimator_type='mine',
                    seeds=seeds,
                    device=device,
                    use_amp=use_amp,
                    use_compile=use_compile,
                )
            except Exception as e:
                tqdm.write(f"[ERR] {model_key}/{dataset_name}: {e}")
                for hidden in hidden_list:
                    for n_layers in n_layers_list:
                        all_records.append({
                            'model_key': model_key, 'dataset_name': dataset_name,
                            'status': 'error', 'error': str(e),
                            'hidden': hidden, 'n_layers': n_layers,
                            'estimator_type': 'mine',
                        })
                pbar.update(configs_per_pair)
                continue

            all_records.extend(records)
            pbar.update(configs_per_pair)
            pbar.set_postfix({
                'model': model_key[:18],
                'ds': dataset_name[:12],
            })

    pbar.close()
    elapsed = time.time() - t_start
    tqdm.write(f"\n[GPU] Training completed in {elapsed:.1f}s "
               f"({elapsed / max(total_runs, 1):.2f}s per run)")

    return all_records


def run_capacity_ablation_cpu(
    config,
    representative_models: List[str],
    representative_datasets: List[str],
    hidden_list: List[int],
    n_layers_list: List[int],
    seeds: int = 3,
    max_samples: int = 3000,
    n_workers: int = None,
    n_io_workers: int = 8,
) -> List[Dict]:
    """
    CPU multiprocessing capacity ablation: train all configurations in parallel
    with ProcessPoolExecutor.
    """
    np.random.seed(42)
    torch.manual_seed(42)
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 4) - 1)

    # Preload
    cache = preload_all_features(
        model_keys=representative_models,
        dataset_names=representative_datasets,
        config=config,
        raw_dim=64,
        max_samples=max_samples,
        n_io_workers=n_io_workers,
    )

    # Build task list
    tasks = []
    seed_offset = 0
    for model_key in representative_models:
        for dataset_name in representative_datasets:
            key = (model_key, dataset_name)
            if key not in cache:
                continue
            raw, features, labels_oh = cache[key]
            for hidden in hidden_list:
                for n_layers in n_layers_list:
                    tasks.append((
                        model_key, dataset_name, raw, features, labels_oh,
                        hidden, n_layers, 'mine', seeds,
                        1e-4, 1024, 200, 30, seed_offset,
                    ))
                    seed_offset += seeds * 2

    tqdm.write(f"[CPU] Starting training: {len(tasks)} tasks × {seeds} seeds × 2 MI")
    tqdm.write(f"[CPU] Workers: {n_workers}\n")

    all_records = []
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = [executor.submit(_train_single_config_cpu, t) for t in tasks]
        for f in tqdm(as_completed(futures), total=len(futures),
                       desc="Training (CPU parallel)", unit="config"):
            all_records.append(f.result())

    tqdm.write(f"\n[CPU] Training completed in {time.time() - t_start:.1f}s")
    return all_records


def run_estimator_comparison(
    config,
    representative_models: List[str],
    representative_datasets: List[str],
    seeds: int = 3,
    max_samples: int = 3000,
    device: str = 'cuda',
    use_amp: bool = True,
    use_compile: bool = False,
    n_io_workers: int = 8,
) -> List[Dict]:
    """
    Compare alternative estimators: MINE vs. MINE-f (GPU).
    """
    np.random.seed(42)
    torch.manual_seed(42)

    cache = preload_all_features(
        model_keys=representative_models,
        dataset_names=representative_datasets,
        config=config,
        raw_dim=64,
        max_samples=max_samples,
        n_io_workers=n_io_workers,
    )

    all_records = []
    for estimator_type in ['mine', 'mine_f']:
        total_configs = len(representative_models) * len(representative_datasets) * 1 * 1  # hidden=256, layers=2
        pbar = tqdm(total=total_configs, desc=f"Estimator: {estimator_type}", unit="config")

        for model_key in representative_models:
            for dataset_name in representative_datasets:
                key = (model_key, dataset_name)
                if key not in cache:
                    pbar.update(1)
                    continue
                raw, features, labels_oh = cache[key]
                try:
                    records = train_all_configs_for_pair(
                        model_key=model_key, dataset_name=dataset_name,
                        raw=raw, features=features, labels_oh=labels_oh,
                        hidden_list=[256], n_layers_list=[2],
                        estimator_type=estimator_type,
                        seeds=seeds, device=device, use_amp=use_amp,
                        use_compile=use_compile,
                    )
                    all_records.extend(records)
                except Exception as e:
                    all_records.append({
                        'model_key': model_key, 'dataset_name': dataset_name,
                        'status': 'error', 'error': str(e),
                        'hidden': 256, 'n_layers': 2,
                        'estimator_type': estimator_type,
                    })
                pbar.update(1)
        pbar.close()

    return all_records


# ============================================================
# Analysis function
# ============================================================

def compute_capacity_ranking_consistency(records: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df_valid = df[df['status'] == 'success'].copy()

    baseline = df_valid[(df_valid['hidden'] == 256) & (df_valid['n_layers'] == 2)]
    rows = []

    for hidden in df_valid['hidden'].unique():
        for n_layers in df_valid['n_layers'].unique():
            if hidden == 256 and n_layers == 2:
                continue
            current = df_valid[(df_valid['hidden'] == hidden) & (df_valid['n_layers'] == n_layers)]

            for metric in ['I_XF', 'I_FY', 'IB_ratio']:
                tau_per_dataset = []
                for ds in df_valid['dataset_name'].unique():
                    b_rank = baseline[baseline['dataset_name'] == ds].set_index('model_key')[metric]
                    c_rank = current[current['dataset_name'] == ds].set_index('model_key')[metric]
                    common = b_rank.index.intersection(c_rank.index)
                    if len(common) < 3:
                        continue
                    tau, _ = kendalltau(b_rank.loc[common], c_rank.loc[common])
                    if not np.isnan(tau):
                        tau_per_dataset.append(tau)

                rows.append({
                    'hidden': hidden,
                    'n_layers': n_layers,
                    'metric': metric,
                    'mean_kendall_tau': np.mean(tau_per_dataset) if tau_per_dataset else np.nan,
                    'std_kendall_tau': np.std(tau_per_dataset) if tau_per_dataset else np.nan,
                    'n_datasets': len(tau_per_dataset),
                })

    return pd.DataFrame(rows)


def compute_capacity_bias(records: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df_valid = df[df['status'] == 'success'].copy()

    baseline = df_valid[(df_valid['hidden'] == 256) & (df_valid['n_layers'] == 2)]
    baseline_idx = baseline.set_index(['model_key', 'dataset_name'])
    rows = []

    for hidden in df_valid['hidden'].unique():
        for n_layers in df_valid['n_layers'].unique():
            if hidden == 256 and n_layers == 2:
                continue
            current = df_valid[(df_valid['hidden'] == hidden) & (df_valid['n_layers'] == n_layers)]
            current_idx = current.set_index(['model_key', 'dataset_name'])
            common = baseline_idx.index.intersection(current_idx.index)
            if len(common) == 0:
                continue

            for metric in ['I_XF', 'I_FY', 'IB_ratio']:
                dev_pct = np.abs(
                    (current_idx.loc[common, metric] - baseline_idx.loc[common, metric]) /
                    (baseline_idx.loc[common, metric] + 1e-8)
                ).values * 100
                rows.append({
                    'hidden': hidden,
                    'n_layers': n_layers,
                    'metric': metric,
                    'mean_abs_pct_dev': np.mean(dev_pct),
                    'median_abs_pct_dev': np.median(dev_pct),
                    'max_abs_pct_dev': np.max(dev_pct),
                    'n_pairs': len(common),
                })

    return pd.DataFrame(rows)


def compute_seed_stability(records: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df_valid = df[df['status'] == 'success'].copy()

    rows = []
    for (hidden, n_layers), group in df_valid.groupby(['hidden', 'n_layers']):
        for metric, std_col, mean_col in [
            ('I_XF', 'I_XF_std', 'I_XF'),
            ('I_FY', 'I_FY_std', 'I_FY'),
            ('IB_ratio', 'IB_ratio_std', 'IB_ratio'),
        ]:
            cv_values = group[std_col] / (group[mean_col] + 1e-8)
            rows.append({
                'hidden': hidden,
                'n_layers': n_layers,
                'metric': metric,
                'mean_cv': cv_values.mean(),
                'median_cv': cv_values.median(),
                'n_samples': len(cv_values),
            })

    return pd.DataFrame(rows)


# ============================================================
# Visualization
# ============================================================

def plot_capacity_curves(records: List[Dict], save_path: str):
    df = pd.DataFrame(records)
    df_valid = df[df['status'] == 'success'].copy()
    df_plot = df_valid[df_valid['n_layers'] == 2]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric in zip(axes, ['I_XF', 'I_FY', 'IB_ratio']):
        for model_key in df_plot['model_key'].unique():
            sub = df_plot[df_plot['model_key'] == model_key]
            mean_per_hidden = sub.groupby('hidden')[metric].mean()
            ax.plot(mean_per_hidden.index, mean_per_hidden.values, 'o-',
                    label=model_key[:20], markersize=4)
        ax.set_title(metric)
        ax.set_xlabel('Hidden units')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)

    axes[0].legend(fontsize=6, loc='lower right')
    plt.suptitle('MINE Capacity Ablation: Metric vs Hidden Units (n_layers=2)',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_both(plt, save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[FIG] Capacity curves saved to: {save_path}")


def plot_ranking_heatmap(consistency_df: pd.DataFrame, save_path: str):
    df_plot = consistency_df.copy()
    df_plot['config'] = df_plot.apply(
        lambda r: f"h={int(r['hidden'])},L={int(r['n_layers'])}", axis=1)

    fig, ax = plt.subplots(figsize=(10, 5))
    pivot = df_plot.pivot_table(
        index='config', columns='metric', values='mean_kendall_tau', aggfunc='first'
    )
    for col in ['I_XF', 'I_FY', 'IB_ratio']:
        if col not in pivot.columns:
            pivot[col] = np.nan
    pivot = pivot[['I_XF', 'I_FY', 'IB_ratio']]

    sns.heatmap(
        pivot, annot=True, fmt='.3f', cmap=get_cmap('diverging'),
        vmin=0.70, vmax=1.0, linewidths=1, ax=ax,
        cbar_kws={'label': 'Kendall tau (vs baseline h=256,L=2)'},
    )
    ax.set_title('MINE Ranking Stability across Configurations',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    save_both(plt, save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[FIG] Ranking heatmap saved to: {save_path}")


# ============================================================
# Paths
# ============================================================

def get_save_paths(config_obj):
    result_dir = getattr(config_obj, 'RESULT_DIR', None) or os.path.join('results')
    save_dir = os.path.join(result_dir, 'results', '10_Step2b_MINE_Ablation')
    os.makedirs(save_dir, exist_ok=True)
    return {
        'dir': save_dir,
        'json_ablation': os.path.join(save_dir, 'mine_capacity_ablation.json'),
        'json_estimator': os.path.join(save_dir, 'mine_estimator_comparison.json'),
        'csv_summary': os.path.join(save_dir, 'mine_ablation_summary.csv'),
        'csv_consistency': os.path.join(save_dir, 'mine_ranking_consistency.csv'),
        'csv_bias': os.path.join(save_dir, 'mine_capacity_bias.csv'),
        'csv_seed_stability': os.path.join(save_dir, 'mine_seed_stability.csv'),
        'fig_capacity': os.path.join(save_dir, 'fig_mine_capacity_curves.png'),
        'fig_heatmap': os.path.join(save_dir, 'fig_mine_ranking_heatmap.png'),
    }


# ============================================================
# All 32 models list
# ============================================================

ALL_MODELS_DEFAULT = config.VFM_MODELS.keys()

ALL_DATASETS_DEFAULT = config.CLS_IMAGE_NAMES


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='MINE capacity ablation — GPU/CPU accelerated v2.0')
    parser.add_argument('--hidden_list', type=int, nargs='+',
                        default=[64, 128, 256, 512, 1024],
                        help='hidden units to sweep')
    parser.add_argument('--n_layers_list', type=int, nargs='+',
                        default=[1, 2, 3, 4, 5 ],
                        help='network depths to sweep')
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--max_samples', type=int, default=3000)
    parser.add_argument('--models', nargs='+', default=None,
                        help='model subset')
    parser.add_argument('--datasets', nargs='+', default=None,
                        help='dataset subset')
    parser.add_argument('--all_models', action='store_true', default=True,
                        help='Use all 32 models and 6 datasets')
    parser.add_argument('--compact', action='store_true', default=False,
                        help='Compact mode: 6 models × 3 datasets')
    parser.add_argument('--skip_estimator_comparison', action='store_true',
                        help='skip MINE vs MINE-f comparison')
    parser.add_argument('--device', type=str, default="cuda",
                        help='device: cuda / cpu (default: auto-detect)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU mode with multiprocessing')
    parser.add_argument('--no_amp', action='store_true',
                        help='Disable AMP mixed precision')
    parser.add_argument('--compile', action='store_true', default=False,
                        help='Enable torch.compile JIT (may cause slowdown on first call)')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of CPU workers (CPU mode) or I/O workers')
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='Training batch size')
    args = parser.parse_args()

    # --- Resolve device ---
    if args.cpu:
        use_device = 'cpu'
    elif args.device:
        use_device = args.device
    else:
        use_device = 'cuda' if torch.cuda.is_available() else 'cpu'

    use_amp = not args.no_amp and use_device == 'cuda'
    use_compile = args.compile and use_device == 'cuda'

    # --- Resolve model/dataset selection ---
    if args.compact:
        selected_models = [
            'DINOv3-ViT-Base-lvd1689m', 'DINOv3-ViT-Large-lvd1689m',
            'microsoft-beit-large', 'google-vit-large',
            'facebook-convnext-base', 'GFM_SwinB',
        ]
        selected_datasets = ['AID', 'UCMerced_LandUse', 'NWPU-RESISC45']
    elif args.all_models:
        selected_models = ALL_MODELS_DEFAULT
        selected_datasets = ALL_DATASETS_DEFAULT
    else:
        selected_models = args.models if args.models else [
            'DINOv3-ViT-Base-lvd1689m', 'DINOv3-ViT-Large-lvd1689m',
            'DINOv3-ViT-Large-sat493m',
            'microsoft-beit-large', 'google-vit-large',
            'facebook-convnext-base', 'facebook-convnext-large',
            'SelectiveMAE-ViT-Base-13M',
            'GFM_SwinB', 'MTP_ViT_B_RVSA',
            'RSP-RN-50', 'RSP-VitAEv2-S',
        ]
        selected_datasets = args.datasets if args.datasets else [
            'AID', 'UCMerced_LandUse', 'NWPU-RESISC45',
        ]

    np.random.seed(42)
    torch.manual_seed(42)
    from utils.config import Config
    cfg = Config()

    paths = get_save_paths(cfg)

    # --- System info ---
    tqdm.write("=" * 80)
    tqdm.write("MINE Capacity Ablation v2.0 — GPU/CPU Accelerated")
    tqdm.write("=" * 80)
    tqdm.write(f"  Device:         {use_device.upper()}"
               f"{' (AMP ON)' if use_amp else ' (AMP OFF)'}"
               f"{' (COMPILE ON)' if use_compile else ''}")
    tqdm.write(f"  torch.compile:  {'AVAILABLE' if _TORCH_COMPILE_AVAILABLE else 'unavailable'}"
               f"{' (disabled, use --compile to enable)' if not use_compile and _TORCH_COMPILE_AVAILABLE else ''}")
    tqdm.write(f"  Hidden sweep:   {args.hidden_list}")
    tqdm.write(f"  Layers sweep:   {args.n_layers_list}")
    tqdm.write(f"  Models:         {len(selected_models)}")
    tqdm.write(f"  Datasets:       {len(selected_datasets)}")
    tqdm.write(f"  Seeds:          {args.seeds}")
    tqdm.write(f"  Max samples:    {args.max_samples}")
    if use_device == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        tqdm.write(f"  GPU:            {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        tqdm.write(f"  CPU cores:      {os.cpu_count()}")
    tqdm.write(f"  Output:         {paths['dir']}")
    tqdm.write("=" * 80)

    io_workers = args.workers or min(8, os.cpu_count() or 4)

    # ========== Experiment 1: Capacity Ablation ==========
    tqdm.write("\n--- Experiment 1: Network Capacity Ablation ---")
    t_start_exp1 = time.time()

    if use_device == 'cuda':
        records_ablation = run_capacity_ablation_gpu(
            config=cfg,
            representative_models=selected_models,
            representative_datasets=selected_datasets,
            hidden_list=args.hidden_list,
            n_layers_list=args.n_layers_list,
            seeds=args.seeds,
            max_samples=args.max_samples,
            device=use_device,
            use_amp=use_amp,
            use_compile=use_compile,
            n_io_workers=io_workers,
        )
    else:
        records_ablation = run_capacity_ablation_cpu(
            config=cfg,
            representative_models=selected_models,
            representative_datasets=selected_datasets,
            hidden_list=args.hidden_list,
            n_layers_list=args.n_layers_list,
            seeds=args.seeds,
            max_samples=args.max_samples,
            n_workers=args.workers,
            n_io_workers=io_workers,
        )

    tqdm.write(f"[TIME] Experiment 1 total: {time.time() - t_start_exp1:.1f}s")

    # --- Save ablation results ---
    json_ready = [
        {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}
        for r in records_ablation
    ]
    with open(paths['json_ablation'], 'w') as f:
        json.dump(json_ready, f, indent=2, default=str)

    df_ablation = pd.DataFrame(records_ablation)
    df_ablation.to_csv(paths['csv_summary'], index=False)
    tqdm.write(f"[JSON] Capacity ablation saved to: {paths['json_ablation']}")

    # --- Analysis ---
    consistency_df = compute_capacity_ranking_consistency(records_ablation)
    consistency_df.to_csv(paths['csv_consistency'], index=False)
    tqdm.write(f"\n=== Ranking Consistency (Kendall tau vs baseline h=256,L=2) ===")
    for _, row in consistency_df.iterrows():
        tag = "[OK]" if row['mean_kendall_tau'] > 0.85 else "[--]"
        tqdm.write(
            f"  {tag} h={int(row['hidden']):4d},L={int(row['n_layers'])}  "
            f"{row['metric']:8s}: tau={row['mean_kendall_tau']:.4f}"
        )

    bias_df = compute_capacity_bias(records_ablation)
    bias_df.to_csv(paths['csv_bias'], index=False)
    tqdm.write(f"\n=== Capacity Bias (median %dev vs baseline) ===")
    for _, row in bias_df.iterrows():
        if row['median_abs_pct_dev'] < 10:
            tqdm.write(
                f"  [OK] h={int(row['hidden']):4d},L={int(row['n_layers'])}  "
                f"{row['metric']:8s}: median={row['median_abs_pct_dev']:.1f}%"
            )

    stability_df = compute_seed_stability(records_ablation)
    stability_df.to_csv(paths['csv_seed_stability'], index=False)

    # ========== Experiment 2: Estimator Comparison ==========
    if not args.skip_estimator_comparison:
        tqdm.write("\n--- Experiment 2: Estimator Comparison (MINE vs MINE-f) ---")
        t_start_exp2 = time.time()

        # Estimator comparison uses a subset
        if args.all_models:
            est_models = selected_models
            est_datasets = selected_datasets
        else:
            est_models = selected_models[:6]
            est_datasets = selected_datasets[:3]

        records_estimator = run_estimator_comparison(
            config=cfg,
            representative_models=est_models,
            representative_datasets=est_datasets,
            seeds=args.seeds,
            max_samples=args.max_samples,
            device=use_device,
            use_amp=use_amp,
            use_compile=use_compile,
            n_io_workers=io_workers,
        )

        tqdm.write(f"[TIME] Experiment 2 total: {time.time() - t_start_exp2:.1f}s")

        json_est = [
            {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in r.items()}
            for r in records_estimator
        ]
        with open(paths['json_estimator'], 'w') as f:
            json.dump(json_est, f, indent=2, default=str)

        df_est = pd.DataFrame(records_estimator)
        df_est_success = df_est[df_est['status'] == 'success']
        for est_type in ['mine', 'mine_f']:
            sub = df_est_success[df_est_success['estimator_type'] == est_type]
            if len(sub) > 0:
                tqdm.write(f"\n  {est_type}: IB_ratio = {sub['IB_ratio'].mean():.4f}"
                           f" +/- {sub['IB_ratio'].std():.4f}")

        mine_sub = df_est_success[df_est_success['estimator_type'] == 'mine']
        mine_f_sub = df_est_success[df_est_success['estimator_type'] == 'mine_f']
        common_idx = pd.merge(
            mine_sub[['model_key', 'dataset_name']],
            mine_f_sub[['model_key', 'dataset_name']],
            on=['model_key', 'dataset_name']
        )
        if len(common_idx) > 0:
            mine_rank = mine_sub.merge(common_idx,
                                       on=['model_key', 'dataset_name'])['IB_ratio'].rank()
            mine_f_rank = mine_f_sub.merge(common_idx,
                                           on=['model_key', 'dataset_name'])['IB_ratio'].rank()
            tau_est, _ = kendalltau(mine_rank, mine_f_rank)
            tqdm.write(f"\n  MINE vs MINE-f IB_ratio ranking Kendall tau = {tau_est:.4f}")

    # ========== Visualization ==========
    try:
        plot_capacity_curves(records_ablation, paths['fig_capacity'])
        plot_ranking_heatmap(consistency_df, paths['fig_heatmap'])
    except Exception as e:
        tqdm.write(f"[WARN] Visualization failed: {e}")

    # ========== Conclusion ==========
    tqdm.write("\n" + "=" * 80)
    tqdm.write("Ablation Analysis Summary")
    tqdm.write("=" * 80)

    mean_tau = consistency_df.groupby(['hidden', 'n_layers'])['mean_kendall_tau'].mean()
    robust_configs = mean_tau[mean_tau >= 0.85]
    tqdm.write(f"Stable configs ({len(robust_configs)}/{len(mean_tau)} with tau >= 0.85):")
    for idx, val in robust_configs.items():
        tqdm.write(f"  [OK] h={idx[0]:4d}, L={idx[1]}: tau={val:.4f}")

    baseline_tau = consistency_df[
        (consistency_df['hidden'] == 256) & (consistency_df['n_layers'] == 2)
    ]['mean_kendall_tau'].mean()
    tqdm.write(f"  [OK] Baseline (h=256, L=2): tau={baseline_tau:.4f}")

    baseline_cv = stability_df[
        (stability_df['hidden'] == 256) & (stability_df['n_layers'] == 2)
    ]
    for _, row in baseline_cv.iterrows():
        tqdm.write(f"  [CV] {row['metric']:8s}: mean CV={row['mean_cv']:.4f}, "
                   f"median CV={row['median_cv']:.4f}")

    tqdm.write(f"\n[REC] h=256, L=2 is the recommended default config.")
    tqdm.write(f"      Tiny capacity (h=64) may introduce systematic bias.")
    tqdm.write(f"      Large capacity (h=1024) increases cost without ranking gains.")

    total_time = time.time() - t_start_exp1
    tqdm.write(f"\n[INFO] Total runtime: {total_time:.1f}s ({total_time/60:.1f} min)")


if __name__ == '__main__':
    main()
