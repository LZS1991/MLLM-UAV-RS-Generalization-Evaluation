"""R20 公共层：只做三件事，定位 r19 模块、切输出目录、补两个小工具。

设计原则（与 r19 一致，勿改）：
1. **不重写 r19 的任何逻辑**。路径探测、COCO 序列键、chance 精确式、CSV/TeX 写出
   全部来自 ``06_protocol_sensitivity/r19_00_common.py``；读侧/打分/随机删减来自
   ``06_protocol_sensitivity/r19_01_series_masked.py``。本文件只做 import 与封装。
2. **输出目录必须分开**。r19 的 OUT 里放着已被论文引用的归档表（T1/T5/...），
   R20 若写进同一目录会覆盖证据。故 ``C.set_out`` 到 ``07_uavdt_four_condition_out``，
   可用环境变量 ``R20_OUT`` 覆盖（另一台机器用）。
3. **缺 r19 就硬失败**。静默降级会让"复现"变成"看起来跑通了"。

自检：``python r20_00_common.py`` 打印 DATA / FEAT_DET / COCO / OUT 与 r19 模块版本，退出码 0。
"""
from __future__ import annotations

import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
R19_DIR = os.path.join(REPO, "06_protocol_sensitivity")

R20_VERSION = "r20.0 (2026-11-20)"

if not os.path.isdir(R19_DIR):
    sys.stderr.write(
        "\n[R20][FATAL] 找不到复用模块目录：\n    %s\n"
        "本包不复制 r19 的逻辑，必须与 06_protocol_sensitivity/ 同仓库并列存放。\n"
        "请把 07_uavdt_four_condition/ 放到仓库根下的 06_protocol_sensitivity/ 旁边，"
        "或设置环境变量指向正确的仓库布局。\n" % R19_DIR)
    raise SystemExit(2)

if R19_DIR not in sys.path:
    sys.path.insert(0, R19_DIR)

try:
    import r19_00_common as C            # noqa: E402
    import r19_01_series_masked as S     # noqa: E402
except Exception as e:                                            # noqa: BLE001
    sys.stderr.write(
        "\n[R20][FATAL] 导入 r19 模块失败：%s: %s\n"
        "    sys.path[0] = %s\n"
        "    r19_00_common 需要 numpy；本包不需要 torch。\n"
        "    若报 ModuleNotFoundError: No module named 'numpy'，说明用错了解释器。\n"
        % (type(e).__name__, e, R19_DIR))
    raise SystemExit(2)

# ---------------------------------------------------------------- 输出目录
OUT_ENV = os.environ.get("R20_OUT")
OUT_DEFAULT = os.path.join(REPO, "07_uavdt_four_condition_out")
OUT = C.set_out(os.path.normpath(OUT_ENV or OUT_DEFAULT))
os.makedirs(OUT, exist_ok=True)

# 论文侧 14 个代表 checkpoint（与 r19_01 的 --quick 集合逐字一致，勿随手动）
MODELS14 = [
    "DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-sat493m",
    "RSP-VitAEv2-S", "RSP-RN-50",
    "SelectiveMAE-ViT-Base-4M", "facebook-vit-mae-base", "microsoft-beit-large",
    "timm-eva02-large",
    "google-vit-base", "facebook-convnext-base", "microsoft-swinv2-base",
    "timm-deit3_large",
    "Sentinel2_SwinB_MI_RGB", "Aerial_SwinB_MI",
]

# 论文表 10 / 摘要 / §3.8.3 引用的数值基准（seed=20261117，每类 300 查询）
PAPER = {
    "dataset": "UAVDT_COCO_cropped_objects_224",
    "seed": 20261117,
    "max_per_class": 300,
    "n_query": 900,
    "n_gallery": 148814,
    "R1_none": 0.851032,
    "R1_series": 0.396667,
    "mAP_none": 0.350,
    "mAP_series": 0.340,
    "chance_mAP_none": 0.333385,
    "chance_mAP_series": 0.332445,
    "R1_rand_class_matched": 0.848,
}

_LOG = []


def log(msg):
    line = "[%s] %s" % (C.time.strftime("%H:%M:%S"), msg)
    _LOG.append(line)
    print(line, flush=True)


# ---------------------------------------------------------------- 工具
kendall_tau = C.kendall_tau


def boot_ci_units(values, units, n_boot=1000, seed=20261120, alpha=0.05,
                  weight=None, min_units=5):
    """按**重抽样单位**聚合后的百分位区间。

    ``values`` 是逐查询（或逐"模型×查询"）的一个数；``units`` 是对应的重抽样键
    （UAVDT/VisDrone 用采集序列，其余用源影像）。先把同一单位内的值按 ``weight``
    求加权平均，得到"单位->一个数"，再对单位重抽 ``n_boot`` 次取百分位区间。

    为什么必须这样：把同一段视频的相邻帧当独立样本重抽会把 CI 做窄 3-10 倍。
    本函数**不做**查询级重抽，这是硬约束。

    返回 ``(lo, hi, point, n_units)``；单位数 < ``min_units`` 时返回 nan 三元组，
    并保留真实单位数，让调用方能写出"不可估"而不是假区间。
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    u = np.asarray(units, dtype=object).ravel()
    if v.size != u.size:
        raise ValueError("values/units 长度不一致：%d vs %d" % (v.size, u.size))
    w = (np.ones_like(v) if weight is None
         else np.asarray(weight, dtype=np.float64).ravel())
    ok = np.isfinite(v) & np.isfinite(w)
    v, u, w = v[ok], u[ok], w[ok]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan"), 0
    keys = sorted({str(x) for x in u})
    d = np.zeros(len(keys))
    ww = np.zeros(len(keys))
    idx = {k: i for i, k in enumerate(keys)}
    pos = np.array([idx[str(x)] for x in u], dtype=np.int64)
    np.add.at(d, pos, w * v)
    np.add.at(ww, pos, w)
    nz = ww > 0
    d, ww = d[nz] / ww[nz], ww[nz]
    n = int(d.size)
    if n < min_units:
        return float("nan"), float("nan"), float("nan"), n
    point = float((ww * d).sum() / ww.sum())
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        k = rng.integers(0, n, size=n)
        boots[i] = (ww[k] * d[k]).sum() / ww[k].sum()
    return (float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))),
            point, n)


def write_csv(name, rows, keys=None):
    """薄封装：相对文件名落到 OUT，绝对路径原样。编码/换行/引号由 r19 保证。"""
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


def fmt(v, nd=4):
    return C.tex_num(v, nd)


def check(label, got, want, tol=0.0, extra=""):
    """把判据统一成一行可扫描的 PASS/FAIL，并返回布尔。

    ``tol`` 用于"指标应等于论文值"的容差判据；计数类判据用 tol=0。
    """
    if isinstance(want, str) or isinstance(got, str):
        ok = str(got) == str(want)
        msg = "%-46s got=%-14s want=%-14s %s %s" % (
            label, got, want, "PASS" if ok else "FAIL", extra)
    else:
        ok = abs(float(got) - float(want)) <= float(tol)
        msg = "%-46s got=%-14.6f want=%-14.6f tol=%-8.6f %s %s" % (
            label, float(got), float(want), float(tol),
            "PASS" if ok else "FAIL", extra)
    print("  " + msg, flush=True)
    _LOG.append("  " + msg)
    return ok


def result_block(checks, title="判据"):
    """汇总一组判据，返回 (n_pass, n_total)，并打印结论。"""
    n_pass = sum(1 for c in checks if c)
    n_tot = len(checks)
    print("\n  %s：%d/%d PASS%s" % (title, n_pass, n_tot,
                                   "" if n_pass == n_tot else
                                   "  <-- 有 FAIL，见上"), flush=True)
    _LOG.append("  %s：%d/%d PASS" % (title, n_pass, n_tot))
    return n_pass, n_tot


def require_data(dataset, need_coco=False):
    """跑前检查数据是否就位，缺什么就说什么，不猜。"""
    ok = True
    if not os.path.isdir(os.path.join(C.FEAT_DET, dataset)):
        print("  [MISSING] 特征目录不存在：%s" % os.path.join(C.FEAT_DET, dataset))
        ok = False
    if need_coco and not C.coco_name(dataset):
        print("  [MISSING] COCO 目录未识别到 %s 对应的标注集" % dataset)
        ok = False
    return ok


def main():
    print("R20 common 自检  version=%s" % R20_VERSION)
    print("  REPO      %s" % REPO)
    print("  R19_DIR   %s" % R19_DIR)
    for k in ("DATA", "FEAT_DET", "FEAT_CLS", "COCO", "TABLES", "OUT"):
        print("  %-9s %s" % (k, C.PATHS.get(k) or "<missing>"))
    print("  r19 modules: r19_00_common=%s" % C.__file__)
    print("               r19_01_series_masked=%s" % S.__file__)
    print("  numpy %s / python %s" % (np.__version__, sys.version.split()[0]))
    print("  OUT writable %s" % os.access(OUT, os.W_OK))
    print("  14 models   %d" % len(MODELS14))
    bad = [k for k in ("DATA", "FEAT_DET", "OUT") if not C.PATHS.get(k)]
    if bad:
        print("\n缺少必需路径：%s" % ", ".join(bad))
        return 1
    # 轻量一致性检查：chance 精确式在 r19 里已有自检，这里只验一个已知值
    v = C.expected_AP(148814, 1)
    print("  expected_AP(148814,1)=%.6f（应≈0.333385）" % v)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
