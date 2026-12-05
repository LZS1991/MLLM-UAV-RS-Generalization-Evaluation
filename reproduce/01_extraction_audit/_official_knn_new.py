#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_official_knn_new.py：用官方 k-NN 脚本的实现跑「重抽后」特征

为什么需要
----------
`C_check_metrics.py` 里的 k-NN 是本地重新实现的，与官方
`07_Step2_01_K-NN_non_parametric_feature_discriminability.py` 有系统偏差：
同一批归档特征上，我的实现平均低 0.67 个点（范围 −1.31…+0.08）。
如果「旧值」取官方汇总表、「新值」取我的实现，两组数不在同一标尺上，
组间排序的 0.3 个点级差异会被这个偏差淹没。

本脚本直接 import 官方模块的 `run_knn_experiment()`，只把 FEATURE_DIR
指向 `_repaired`，产出与归档汇总表同标尺的新值。

用法：
    python 01_extraction_audit/_official_knn_new.py
输出：
    revision_out/C_knn_official_new.csv
"""
import importlib.util
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(REPO)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

# 本机数据在 G:（config.py 现指向另一台机器的 E:），内存里改回
from utils.config import Config                                    # noqa: E402
G = "G:/02_PaperData/20251102_MLLMGeneralizationEvaluation/"
Config.DATASET_DIR = G
Config.TORCH_WEIGHTS_PATH = "G:/98_MLLMModels/hub/checkpoints/"
Config.CUSTOM_CACHE_DIR = "G:/98_MLLMModels/huggingface/"
Config.RESULT_DIR = G + "00_Result/"

SCRIPT = os.path.join(PROJECT_ROOT,
                      "07_Step2_01_K-NN_non_parametric_feature_discriminability.py")
MODELS = ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]


class _NullBar:
    def update(self, *a, **k):
        pass

    def close(self):
        pass


def main():
    spec = importlib.util.spec_from_file_location("official_knn", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # 只加载函数，不触发 __main__ 块

    feat_dir = os.path.join(Config.RESULT_DIR,
                            "cache/00_Step1_VFM_classification_extraction_features_repaired")
    print(f"特征目录 {feat_dir}")
    if not os.path.isdir(feat_dir):
        print("[FATAL] 目录不存在")
        return 2

    rows = []
    for model in MODELS:
        for ds in Config.CLS_IMAGE_NAMES:
            fp = os.path.join(feat_dir, f"{model}_{ds}_feat.npy")
            if not os.path.exists(fp):
                print(f"  [skip] 缺 {os.path.basename(fp)}")
                continue
            print(f"  {model} | {ds} ...", flush=True)
            try:
                summary = mod.run_knn_experiment(model, feat_dir, ds,
                                                 Config.DATASET_DIR, 224, _NullBar())
                rows.extend(summary)
                k5 = [s for s in summary if s["k"] == 5][0]
                print(f"    k=5 top1={k5['Top1_mean']:.2f}%")
            except Exception as e:                                 # noqa: BLE001
                print(f"    [fail] {type(e).__name__}: {e}")

    if not rows:
        print("[FATAL] 无结果")
        return 1
    df = pd.DataFrame(rows)
    df["Per_class_str"] = df["Per_class_accuracy_mean"].apply(
        lambda d: "; ".join(f"{c}:{v:.1f}" for c, v in d.items()))
    out = os.path.join(REPO, "revision_out", "C_knn_official_new.csv")
    df[["Model", "Dataset", "k", "Top1_mean", "Top1_std", "Top5_mean",
        "Top5_std", "Per_class_str"]].to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n写出 {out}（{len(df)} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
