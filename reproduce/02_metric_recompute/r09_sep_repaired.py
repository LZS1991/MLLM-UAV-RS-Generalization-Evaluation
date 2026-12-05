#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r09_sep_repaired.py：用现有 SEP 脚本对重抽特征算 LC 与 H_spec

为什么需要包装
--------------
`10_Step1_sep_spectral_analysis.py` 只认 `config.vfm_feature_cache_dir_cls`（归档特征）
与 `config.RESULT_DIR`（归档结果目录）。直接跑会用旧特征、并覆盖既有结果。

本脚本在 import 之前改 `Config` 的**类属性**，把特征目录指向 `_repaired`、
把输出目录指到 02_metric_recompute_out，然后按原脚本的 CLI 调用它的 `main()`。

注意
----
* 原脚本在模块级计算 `get_save_paths(cfg)`，因此必须在 import 之前改类属性，
  import 之后再改实例属性来不及。
* SEP 的 `--max_samples` 是**硬上限**（`if N > max_samples: choice`），传 0 会抽成空集。
  默认 1000 与原分析一致；要全量请传一个大数，如 `--max-samples 200000`。

用法
----
    python 02_metric_recompute/r09_sep_repaired.py
    python 02_metric_recompute/r09_sep_repaired.py --K 10 --max-samples 1000
    python 02_metric_recompute/r09_sep_repaired.py --models GFM_SwinB

输出
----
    写入 02_metric_recompute_out/sep/ 下，文件名沿用原脚本约定。
    终端会打印原脚本的进度与写出的路径。
"""
import argparse
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402

PROJECT_ROOT = os.path.dirname(REPO)
SEP = os.path.join(PROJECT_ROOT, "10_Step1_sep_spectral_analysis.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    C.preflight()
    C.info()
    if not os.path.exists(SEP):
        print(f"[FATAL] 找不到 {SEP}")
        return 2

    outdir = os.path.join(C.OUT, "sep")
    os.makedirs(outdir, exist_ok=True)

    # ★ 必须在 import 之前改类属性
    from utils.config import Config as _Cfg
    _Cfg.vfm_feature_cache_dir_cls = C.PATHS["REPAIRED"]
    _Cfg.RESULT_DIR = outdir
    _Cfg.DATASET_DIR = C.PATHS["DATASET_DIR"]
    if os.environ.get("R12_TORCH_WEIGHTS"):
        _Cfg.TORCH_WEIGHTS_PATH = os.environ["R12_TORCH_WEIGHTS"]
    print(f"特征目录 -> {C.PATHS['REPAIRED']}")
    print(f"输出目录 -> {outdir}")

    spec = importlib.util.spec_from_file_location("sep_mod", SEP)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:                                         # noqa: BLE001
        print("=" * 74)
        print("[FATAL] 无法加载 SEP 脚本：")
        print(f"    {SEP}")
        print(f"    {type(e).__name__}: {e}")
        print("=" * 74)
        return 3

    models = args.models or C.FIXED
    sys.argv = [SEP, "--K", str(args.K), "--max_samples", str(args.max_samples),
                "--models", *models]
    print(f"以参数调用：{' '.join(sys.argv[1:])}\n")
    try:
        mod.main()
    except SystemExit as e:
        return int(e.code or 0)
    print(f"\n完成。SEP 输出应在 {outdir} 下。")
    print("请核对 GFM 与 MTP 的 LC、H_spec 是否已更新；")
    print("若原脚本把结果写成 mlrsnet 之类的固定文件名，注意它会覆盖上一轮。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
