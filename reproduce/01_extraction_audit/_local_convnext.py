#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_local_convnext.py：仅在本机（数据在 G:）补跑 ConvNeXt 的 D/E

为什么需要它：revision_out 里的 D/E 是另一台机器（数据在 E:）跑出的旧版，
当时 common.tokens() 还没有 convnext 分支，ConvNeXt 全部失败。
本机 config.py 现在指向 E:（那台机器的路径），本机数据在 G:。
这个脚本只在内存里把路径改回 G:，不修改 utils/config.py。

用法：
    python 01_extraction_audit/_local_convnext.py D
    python 01_extraction_audit/_local_convnext.py E
"""
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(REPO)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

G = "G:/"
from utils.config import Config                                    # noqa: E402

Config.DATASET_DIR = G + "02_PaperData/20251102_MLLMGeneralizationEvaluation/"
Config.TORCH_WEIGHTS_PATH = G + "98_MLLMModels/hub/checkpoints/"
Config.CUSTOM_CACHE_DIR = G + "98_MLLMModels/huggingface/"
Config.RESULT_DIR = G + "02_PaperData/20251102_MLLMGeneralizationEvaluation/00_Result/"
Config.vfm_feature_cache_dir_cls = os.path.join(
    Config.RESULT_DIR, "cache/00_Step1_VFM_classification_extraction_features")
Config.vfm_feature_cache_dir_det = os.path.join(
    Config.RESULT_DIR, "cache/00_Step1_VFM_detection_extraction_features")

which = (sys.argv[1] if len(sys.argv) > 1 else "D").upper()
script = os.path.join(HERE, {"D": "D_preproc_sensitivity.py",
                             "E": "E_readout_sensitivity.py"}[which])
sys.argv = [script,
            "--models", "facebook-convnext-large",
            "--datasets", "AID", "HelloRS32",
            "--out", os.path.join(REPO, "revision_out",
                                  "D_preproc_sensitivity.csv" if which == "D"
                                  else "E_readout_sensitivity.csv")]
print(f"临时路径 -> {Config.DATASET_DIR}")
runpy.run_path(script, run_name="__main__")
