#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r01_official_knn.py：用官方 k-NN 脚本的实现重跑 3 个重抽模型

为什么必须用官方实现
--------------------
`01_extraction_audit/C_check_metrics.py` 里的 k-NN 是本地重写的，与官方
`07_Step2_01_K-NN_non_parametric_feature_discriminability.py` 有系统偏差：
同一批归档特征上本地实现平均低 0.665 点（范围 −1.31 … +0.08），
GFM 上最大到 −2.25 点。论文表格若新旧混用，组间 1 点级的排序会被偏差淹没。

本脚本直接调用官方模块的 `run_knn_experiment()`，只把特征目录换到 `_repaired`。

用法
----
    python 02_metric_recompute/r01_official_knn.py
    python 02_metric_recompute/r01_official_knn.py --all      # 32 个模型全跑（用于整体核对）

输出
----
    02_metric_recompute_out/R01_knn_official_repaired.csv   3 模型 × 6 数据集 × 4 个 k
"""
import argparse
import importlib.util
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402

REPO = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(REPO)
OFFICIAL = os.path.join(
    PROJECT_ROOT, "07_Step2_01_K-NN_non_parametric_feature_discriminability.py")


class _NullBar:
    def update(self, *a, **k):
        pass

    def close(self):
        pass


def main():
    C.preflight()
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="32 个模型全跑（慢，但可整体核对官方口径）")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    if not os.path.exists(OFFICIAL):
        print(f"[FATAL] 找不到官方脚本：{OFFICIAL}（应位于仓库根 {PROJECT_ROOT}）")
        return 2

    # 官方脚本在模块级读 config，这里先把路径改到本机
    PROJECT_ROOT = os.path.dirname(REPO)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    sys.path.insert(0, REPO)
    from utils.config import Config
    Config.DATASET_DIR = C.PATHS["DATASET_DIR"]
    spec = importlib.util.spec_from_file_location("official_knn", OFFICIAL)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)      # 只加载函数，不触发 __main__
    except Exception as e:                                     # noqa: BLE001
        print("=" * 74)
        print("[FATAL] cannot import the official k-NN script:")
        print("    %s" % OFFICIAL)
        print("    %s: %s" % (type(e).__name__, e))
        print("  This step needs torch (the official script imports it).")
        print("  Skip r01 on machines without torch; r02-r06 do not need it.")
        print("=" * 74)
        return 3

    models = args.models or (C.load_model_list() if args.all else C.FIXED)
    feat_dir = C.PATHS["REPAIRED"]
    print(f"特征目录 {feat_dir}")
    print(f"模型 {len(models)} 个 × 数据集 {len(C.DATASETS)} 个\n")

    rows = []
    n_tot = len(models) * len(C.DATASETS)
    k_done = 0
    C.reset_prog()
    for m in models:
        for ds in C.DATASETS:
            k_done += 1
            fp = os.path.join(feat_dir, f"{m}_{ds}_feat.npy")
            if not os.path.exists(fp):
                print(f"  [skip] 缺 {os.path.basename(fp)}")
                continue
            try:
                s = mod.run_knn_experiment(m, feat_dir, ds,
                                           C.PATHS["DATASET_DIR"], 224, _NullBar())
                rows.extend(s)
                k5 = [x for x in s if x["k"] == 5][0]
                C.prog(k_done, n_tot, f"{m} | {ds}",
                       f"k5={k5['Top1_mean']:.2f}%")
            except Exception as e:                                 # noqa: BLE001
                C.prog(k_done, n_tot, f"{m} | {ds}", "FAIL")
                print(f"        {type(e).__name__}: {e}")

    if not rows:
        print("[FATAL] 无结果")
        return 1
    df = pd.DataFrame(rows)
    df["Per_class_str"] = df["Per_class_accuracy_mean"].apply(
        lambda d: "; ".join(f"{k}:{v:.1f}" for k, v in d.items()))
    out = df[["Model", "Dataset", "k", "Top1_mean", "Top1_std",
              "Top5_mean", "Top5_std", "Per_class_str"]]
    p = os.path.join(C.OUT, "R01_knn_official_repaired.csv")
    out.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"\n写出 {p}（{len(out)} 行）")

    # 顺带给出 k=5 的 18 格对照
    new5 = (df[df.k == 5][["Model", "Dataset", "Top1_mean"]]
            .rename(columns={"Top1_mean": "knn_official_new"}))
    try:
        old = C.table("S13.2_kNN_metrics_summary.csv")
        old = old[old.k == 5][["Model", "Dataset", "Top1_mean"]].rename(
            columns={"Top1_mean": "knn_official_old"})
        j = new5.merge(old, on=["Model", "Dataset"], how="left")
        j["delta"] = (j.knn_official_new - j.knn_official_old).round(2)
        print("\n新旧对照（同一实现口径）")
        print(j.to_string(index=False))
        j.to_csv(os.path.join(C.OUT, "R01_knn_delta_official.csv"),
                 index=False, encoding="utf-8-sig")
    except Exception as e:                                         # noqa: BLE001
        print(f"（旧值对照跳过：{e}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
