#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r08_rmean.py：补 tab:pca 的 R̄_mean（归一化前的特征范数均值）

为什么必须重跑前向
------------------
`R_mean = (1/N) Σ ||f(x_i)||_2` 定义在 **L2 归一化之前**（主文 Eq. 1）。
而缓存里的 `*_feat.npy` 已经按行做过 L2 归一化（实测 32 个模型 `||x||` 恒为
1.0000），所以从缓存算出的 R_mean 恒等于 1，没有意义。

本脚本直接加载骨干网，跑到池化向量为止、**不做 L2**，记录每行的范数。

口径
----
* 池化方式与主分析一致：`common.from_tokens(readout="pooled")`，即对 token 序列
  做均值（GFM 为 stage0 的 128 维 patch token，MTP 为 patch token 均值）。
* 前处理与主分析一致：`common.build_transform(in_size, IMAGE_MEAN, IMAGE_STD)`。
* 默认对每个数据集的全量影像计算；`--n-per-dataset` 可抽样（需在正文注明）。

用法
----
    python 02_metric_recompute/r08_rmean.py                    # 3 模型 × 6 数据集，全量
    python 02_metric_recompute/r08_rmean.py --n-per-dataset 2000
    python 02_metric_recompute/r08_rmean.py --models GFM_SwinB --datasets UCMerced_LandUse

输出
----
    R08_rmean.csv    Model, Dataset, R_mean, n_images, d_feat
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "01_extraction_audit"))
import r00_common as C                                              # noqa: E402

# ★ 必须在 import common 之前改 Config 的**类属性**：
#   01_extraction_audit/common.py 在模块级就把 GFM_CODE = join(TORCH_WEIGHTS_PATH, ...)
#   算成了常量，import 之后再改实例属性已经来不及。
from utils.config import Config as _Cfg                       # noqa: E402
_Cfg.DATASET_DIR = C.PATHS["DATASET_DIR"]
if os.environ.get("R12_TORCH_WEIGHTS"):
    _Cfg.TORCH_WEIGHTS_PATH = os.environ["R12_TORCH_WEIGHTS"]
if os.environ.get("R12_CUSTOM_CACHE"):
    _Cfg.CUSTOM_CACHE_DIR = os.environ["R12_CUSTOM_CACHE"]
_Cfg.vfm_feature_cache_dir_cls = C.PATHS["ARCHIVE"]

import common as R9          # 01_extraction_audit/common.py：加载器 + 前处理 + 池化  # noqa: E402


def pooled_norms(model, dataset, n_per_dataset=0, batch_size=32):
    """返回该 (model, dataset) 的池化向量范数数组（未做 L2）。"""
    import torch
    from PIL import Image

    root = os.path.join(C.PATHS["DATASET_DIR"], dataset)
    # 枚举方式与主抽取一致：类名 sorted，类内保持原始顺序，扩展名白名单
    paths = []
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if os.path.isdir(d):
            paths += [os.path.join(d, f) for f in os.listdir(d)
                      if f.lower().endswith(C.IMG_EXT)]
    if n_per_dataset and len(paths) > n_per_dataset:
        paths = list(np.random.default_rng(0).choice(paths, n_per_dataset, replace=False))

    L = R9.load(model, want_processor=False)
    mean, std = R9.config.IMAGE_MEAN, R9.config.IMAGE_STD
    tf = R9.build_transform(L.in_size, mean, std)

    dev = next(L.model.parameters()).device      # 模型可能停在 CPU，按它来
    norms = []
    for s in range(0, len(paths), batch_size):
        batch = paths[s:s + batch_size]
        px = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch]).to(dev)
        t, nd = R9.tokens(L, px)
        z = R9.from_tokens(L, t, nd, readout="pooled")      # 未归一化
        norms.append(z.detach().cpu().norm(dim=1).numpy())
        if s % (batch_size * 20) == 0:
            print(f"      {model}|{dataset}  {s + len(batch)}/{len(paths)}", flush=True)
    dim = z.shape[1]
    del L
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(norms), dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--n-per-dataset", type=int, default=0)
    args = ap.parse_args()

    C.preflight()
    C.info()
    models = args.models or C.FIXED
    datasets = args.datasets or C.DATASETS
    print(f"模型 {len(models)}  数据集 {len(datasets)}  "
          f"每集上限 {args.n_per_dataset or '全量'}\n")

    rows, tot, k = [], len(models) * len(datasets), 0
    C.reset_prog()
    for m in models:
        for ds in datasets:
            k += 1
            try:
                v, dim = pooled_norms(m, ds, args.n_per_dataset)
                rows.append(dict(model=m, dataset=ds,
                                 R_mean=round(float(v.mean()), 3),
                                 R_mean_sd=round(float(v.std()), 3),
                                 n_images=int(len(v)),
                                 d_feat=int(dim)))
                C.prog(k, tot, f"{m} | {ds}",
                       f"R_mean={v.mean():.2f} n={len(v)}")
            except Exception as e:                                 # noqa: BLE001
                C.prog(k, tot, f"{m} | {ds}", "FAIL")
                print(f"        {type(e).__name__}: {e}")
    C.write_csv(rows, "R08_rmean.csv", ["model", "dataset"])
    print("\n提示：R_mean ≈ 0.98·sqrt(d_feat)。若某行显著偏离该比例，先查加载是否正常。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
