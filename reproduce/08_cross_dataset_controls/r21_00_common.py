"""R21 公共层：在 R20 之上再起一层，只换输出目录。

R21 做三件事（对应 20261121 的专家意见）：
1. VisDrone 的三条件复现（检验"序列泄漏导致虚高"能否跨数据集重现）；
2. UAVDT 逐序列分解（把 45 pp 的下降摊到 46 个采集序列上）；
3. 七组 vs 九组的可引用台账 + 场景分组"同一 subsample"核对。

**不复制任何逻辑**：读侧/打分/随机删减/汇总全部来自
``06_protocol_sensitivity/r19_01_series_masked.py``，经由 ``07_uavdt_four_condition/r20_00_common.py``
导入；R21 的 ``r21_01`` 直接调用 ``r20_01.score_model``，因此 VisDrone 与 UAVDT
的算法路径逐行相同（只有 dataset 参数不同）。

自检：``python r21_00_common.py`` 打印路径与可复用模块位置，退出码 0。
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
R20_DIR = os.path.join(REPO, "07_uavdt_four_condition")

R21_VERSION = "r21.0 (2026-11-21)"

if not os.path.isdir(R20_DIR):
    sys.stderr.write(
        "\n[R21][FATAL] 找不到 r20 模块目录：\n    %s\n"
        "R21 不复制 r20/r19 的逻辑，必须与 07_uavdt_four_condition/ 并列存放。\n" % R20_DIR)
    raise SystemExit(2)
if R20_DIR not in sys.path:
    sys.path.insert(0, R20_DIR)

try:
    import r20_00_common as R            # 它内部已 import r19_00_common / r19_01_series_masked
    import r20_01_uavdt_retention as R1  # 复用 score_model / summarize / _save_cell
    import r20_05_report as R5           # 复用 _num / _get 等排版工具
except Exception as e:                                            # noqa: BLE001
    sys.stderr.write("\n[R21][FATAL] 导入 r20 模块失败：%s: %s\n" % (type(e).__name__, e))
    raise SystemExit(2)

C, S = R.C, R.S

OUT_DEFAULT = os.path.join(REPO, "08_cross_dataset_controls_out")
OUT = C.set_out(os.path.normpath(os.environ.get("R21_OUT") or OUT_DEFAULT))
os.makedirs(OUT, exist_ok=True)

# R20 的产物目录（逐序列分解要读它的 cells/）
R20_OUT = os.path.normpath(os.environ.get("R20_OUT")
                           or os.path.join(REPO, "07_uavdt_four_condition_out"))

DS_VSD = "VisDrone2019-DET-COCO_cropped_objects_224"
DS_UAVDT = "UAVDT_COCO_cropped_objects_224"
MODELS14 = list(R.MODELS14)

# 论文/归档侧的核对值（**只用于对账，不参与任何数值填充**）
EXPECT_VSD = {"R1_none": 0.252, "mAP_none": 0.128,
              "R1_series": 0.248, "mAP_series": 0.128,
              "chance_mAP": 0.100}
EXPECT_PER_SERIES = {"n_series": 46, "min": 0.000, "q1": 0.147, "median": 0.387,
                     "q3": 0.515, "max": 0.698,
                     "share_top1": 0.044, "share_top3": 0.127,
                     "share_top5": 0.205, "share_top10": 0.388}


def log(msg):
    print("[%s] %s" % (C.time.strftime("%H:%M:%S"), msg), flush=True)


def write_csv(name, rows, keys=None):
    path = name if os.path.isabs(name) else os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path) or OUT, exist_ok=True)
    C.write_csv(path, rows, keys=keys)
    return path


def write_tex(name, header, rows, **kw):
    path = name if os.path.isabs(name) else os.path.join(OUT, name)
    os.makedirs(os.path.dirname(path) or OUT, exist_ok=True)
    C.write_tex(path, header, rows, **kw)
    return path


def read_csv(name):
    path = name if os.path.isabs(name) else os.path.join(OUT, name)
    return C.read_csv(path)


fmt = R.fmt
check = R.check
result_block = R.result_block
require_data = R.require_data          # r20 的实现：缺特征/缺 COCO 时明确报错
boot_ci_units = R.boot_ci_units        # 按重抽样单位聚合后的百分位区间


def main():
    print("R21 common 自检  version=%s" % R21_VERSION)
    print("  REPO      %s" % REPO)
    print("  R20_DIR   %s" % R20_DIR)
    for k in ("DATA", "FEAT_DET", "COCO", "TABLES", "OUT"):
        print("  %-9s %s" % (k, C.PATHS.get(k) or "<missing>"))
    print("  R20_OUT   %s" % R20_OUT)
    print("  复用模块：r20_00_common=%s" % R.__file__)
    print("            r20_01=%s（score_model 直接复用）" % R1.__file__)
    print("            r19_01=%s" % S.__file__)
    print("  numpy %s / python %s" % (np.__version__, sys.version.split()[0]))
    nd = os.path.join(R20_OUT, "cells")
    n_cells = len([f for f in os.listdir(nd)
                   if f.startswith("T2_") and f.endswith(".npz")]) if os.path.isdir(nd) else 0
    print("  R20 cells %s（%d 个模型）" % (nd if os.path.isdir(nd) else "<missing>", n_cells))
    bad = [k for k in ("DATA", "FEAT_DET", "OUT") if not C.PATHS.get(k)]
    if bad:
        print("\n缺少必需路径：%s" % ", ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
