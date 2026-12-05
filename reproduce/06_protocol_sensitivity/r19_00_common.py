#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_00_common.py -- 06_protocol_sensitivity 的共享底座（自包含，不 import 旧版本目录）

与 ``05_source_context_readout/r00_common.py`` 的关系
--------------------------------------------
本文件是 r00_common 的**超集拷贝**，不是 import。跨版本耦合会让两边无法独立运行，
所以路径探测、模型分组、chance 水平都重新实现在这里，只保留行为等价。

相对 r00_common 的实质改动
--------------------------
1. 环境变量前缀 ``R17_`` -> ``R19_``，输出默认 ``06_protocol_sensitivity_out``。
2. **行序**：``list_images_like_extraction`` 复刻原始提取脚本的 ``os.listdir``
   未排序顺序。原始提取脚本两处都用未排序 listdir：

      00_Step1_VFM_classification_extraction_features.py
          class_names = sorted(os.listdir(dataset_path))        # 类名排序
          imgs = [ ... for f in os.listdir(cls_dir) ... ]       # 类内不排序  <-- 陷阱
      00_Step1_VFM_detection_extraction_features.py L234
          image_paths = [ ... for f in os.listdir(cls_path) ... ]   # 不排序

   所以重建标签时必须用未排序的 listdir，``sorted()`` 会让 ``.npy`` 的行与文件名错位。
   提供 ``--order {listdir,sorted}`` 开关，默认 ``listdir``；``sorted`` 只用于诊断。
3. **chance mAP 换成精确式**。r00_common 的 ``expected_AP = (n+1)/(N+1)`` 不是
   随机排序下 AP 的期望，它系统性偏低 1.5--2.6 倍（见 ``_selftest_chance``）。
   随机排序下 AP 的精确期望为

       E[AP] = ( H_N + (r-1)/(N-1) * (N - H_N) ) / N ,   H_N = sum_{t=1..N} 1/t

   推导：AP = (1/r) sum_t 1[t relevant] R_t / t，其中 R_t 是前 t 位里的同类数；
   给定第 t 位相关，R_t - 1 ~ Hypergeom(N-1, r-1, t-1)，故
   E[R_t | t relevant] = 1 + (t-1)(r-1)/(N-1)，对 t 求和即得。n=1 时退化为 H_N/N，
   r=N 时退化为 1，两端都对。旧式保留为 ``expected_AP_legacy``，只用于与 r01 对账。
4. ``write_tex``（booktabs + footnotesize，含转义）与 bootstrap 工具。

路径
----
    R19_DATA     含 ``*_cropped_objects_224`` 与六个分类数据集的数据根
    R19_FEAT_DET 目标裁剪特征缓存根
    R19_FEAT_CLS 图像级特征缓存根（*_repaired 优先）
    R19_COCO     原始 COCO 格式标注根
    R19_OUT      结果目录（也可用各脚本的 --out 覆盖）
    R19_TABLES   论文 supporting_materials/tables 目录（r19_03/04 需要）

自检
----
    python r19_00_common.py            # 打印 PATHS 并核对 chance 公式
"""
from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

SPLITS = ("train_data", "val_data")
DET_DATASETS = [
    "DOTA-v2.0_cropped_objects_224",
    "NWPU_VHR-10_cropped_objects_224",
    "RSOD_cropped_objects_224",
    "TGRS-HRRSD_cropped_objects_224",
    "UAVDT_COCO_cropped_objects_224",
    "VisDrone2019-DET-COCO_cropped_objects_224",
]
CLS_DATASETS = ["AID", "HelloRS32", "MLRSNetDataset",
                "Million_AID", "NWPU-RESISC45", "UCMerced_LandUse"]

# 目标级特征由缺陷加载器生成的三个 checkpoint，主稿已撤除其目标级证据
DEFECTIVE = ("GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA")

# 32 个 checkpoint -> 9 个 Paradigm x Domain 组
GROUP = {
    "DINOv3-ViT-Base-lvd1689m": "SS-Disc(N)",
    "DINOv3-ViT-Large-lvd1689m": "SS-Disc(N)",
    "DINOv3-ViT-Large-sat493m": "SS-Disc(RS)",
    "RSP-RN-50": "SS-Disc(RS)",
    "RSP-Swin-T": "SS-Disc(RS)",
    "RSP-VitAEv2-S": "SS-Disc(RS)",
    "SelectiveMAE-ViT-Base-4M": "MIM(RS)",
    "SelectiveMAE-ViT-Base-13M": "MIM(RS)",
    "SelectiveMAE-ViT-Large-4M": "MIM(RS)",
    "SelectiveMAE-ViT-Large-13M": "MIM(RS)",
    "SatMAEPP_rgb": "MIM(RS)",
    "facebook-vit-mae-base": "MIM(N)",
    "facebook-vit-mae-large": "MIM(N)",
    "microsoft-beit-base": "MIM(N)",
    "microsoft-beit-large": "MIM(N)",
    "timm-eva02-base": "MIM(N)",
    "timm-eva02-large": "MIM(N)",
    "GFM_SwinB": "MIM(RS-GFM)",
    "google-vit-base": "Sup(N)",
    "google-vit-large": "Sup(N)",
    "facebook-convnext-base": "Sup(N)",
    "facebook-convnext-large": "Sup(N)",
    "microsoft-swinv2-base": "Sup(N)",
    "microsoft-swinv2-large": "Sup(N)",
    "timm-deit3_base": "Sup(N)",
    "timm-deit3_large": "Sup(N)",
    "Sentinel2_SwinB_SI_RGB": "Sup(RS)",
    "Sentinel2_SwinB_MI_RGB": "Sup(RS)",
    "MTP_ViT_B_RVSA": "Sup(RS-MTP)",
    "MTP_ViT_L_RVSA": "Sup(RS-MTP)",
    "Aerial_SwinB_SI": "Sup(Aer)",
    "Aerial_SwinB_MI": "Sup(Aer)",
}
GROUP_ORDER = ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "MIM(RS-GFM)",
               "Sup(N)", "Sup(RS)", "Sup(RS-MTP)", "Sup(Aer)"]

# 有"采集序列"语义的数据集：可见光无人机视频帧（VisDrone）与无人机视频序列（UAVDT）。
# 其余目标级数据集是静态切片，泄漏单位退化为源影像 id。
SEQUENCE_DATASETS = {
    "UAVDT_COCO_cropped_objects_224",
    "VisDrone2019-DET-COCO_cropped_objects_224",
}
# 已知无 COCO 影像清单的数据集 -> 屏蔽条件不可用，必须显式报 n/a 而不是猜
NO_IMAGE_MAP = {
    "DOTA-v2.0_cropped_objects_224": "COCO 目录只有 DOTA_1.5_COCO，与 v2.0 的影像清单"
                                     "版本不符，文件名无法回溯，故 series 不可用",
    "TGRS-HRRSD_cropped_objects_224": "标注为 VOC/XML（annotations/*.xml），没有 COCO "
                                      "images 数组，文件名无法回溯，故 series 不可用",
    "RSOD_cropped_objects_224": "裁剪文件名的编号是类内局部编号，与 COCO 的 images.id 不同"
                                "尺度：验证集只有 73.7% 的裁剪能回溯到源影像，回溯成功的也"
                                "被随机摊到四个类别前缀上，故 series 键无效（论文仅报未屏蔽"
                                "分数，见 SM S13 与正文表 10）",
}

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")

# 全局行序策略：listdir（复刻提取脚本）或 sorted（仅诊断）
ORDER = "listdir"


# ---------------------------------------------------------------- paths
def _first_dir(cands):
    for p in cands:
        if p and os.path.isdir(p):
            return os.path.normpath(p)
    return ""


def _drives():
    """现有盘符。优先 os.listdrives()（3.12+），否则枚举 A--Z。"""
    try:
        ds = list(os.listdrives())                                  # type: ignore[attr-defined]
        if ds:
            return tuple(d.rstrip("\\/") if len(d) > 2 else d for d in ds)
    except Exception:                                               # noqa: BLE001
        pass
    import string
    return tuple("%s:" % c for c in string.ascii_uppercase
                 if os.path.isdir("%s:%s" % (c, os.sep)))


_DRIVES = _drives()
_SCAN_KW = ("paper", "data", "project", "manuscript", "supporting",
            "论文", "写作", "python", "dataset", "remote")
_BLOCK = ("windows", "$recycle.bin", "program files", "programdata",
          "system volume information", "users", "appdata", "anaconda",
          "node_modules", ".git", "__pycache__", "site-packages", ".conda",
          ".cache", "temp", "tmp")


def _walk_dirs(base, maxdepth, budget=400000):
    """只遍历目录（不列文件），受限深度与预算，逐层产出 (path, depth)。"""
    stack = [(base, 0)]
    seen = 0
    while stack:
        cur, d = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    seen += 1
                    if seen > budget:
                        return
                    try:
                        if not e.is_dir(follow_symlinks=False):
                            continue
                    except OSError:
                        continue
                    yield e.path, d + 1
                    if d + 1 < maxdepth:
                        stack.append((e.path, d + 1))
        except OSError:
            continue


def _hit_of(path):
    """判断一个目录是不是目标；是则返回 'coco'/'tables'/None。"""
    b = os.path.basename(path)
    if b == "OriginData_COCO_format":
        return "coco"
    if b == "tables" and "supporting_materials" in path.replace("\\", "/").lower():
        try:
            fs = os.listdir(path)
        except OSError:
            return None
        if any(f.startswith("S13.4") or f == "S20.5_model_level_table.csv" for f in fs):
            return "tables"
    return None


def scan_paths(maxdepth=6, quiet=False, deep=None):
    """找 COCO 标注根与论文表格目录。

    第一遍只从名字带关键词的一级目录往下走（秒级）；若两类目标有一类没找到，
    且 ``deep`` 未显式关闭，自动转全盘受限深度扫描（一到三分钟）。
    返回 ``{"coco": [...], "tables": [...], "deep": bool}``。
    """
    hits = {"coco": [], "tables": [], "deep": False}

    def collect(bases, depth, prune):
        for base in bases:
            for p, d in _walk_dirs(base, depth):
                if prune and not any(k in os.path.basename(p).lower() for k in _SCAN_KW) \
                        and d > 1:
                    continue
                k = _hit_of(p)
                if k:
                    hits[k].append(p)

    fast_bases = []
    for drv in _DRIVES:
        root = drv + os.sep
        try:
            tops = os.listdir(root)
        except OSError:
            continue
        for t0 in tops:
            if any(b in t0.lower() for b in _BLOCK):
                continue
            if any(k in t0.lower() for k in _SCAN_KW):
                p = os.path.join(root, t0)
                if os.path.isdir(p):
                    fast_bases.append(p)
    if not quiet:
        log("可用盘符 %s；关键词一级目录 %d 个" % (" ".join(_DRIVES), len(fast_bases)))
    collect(fast_bases, maxdepth, prune=False)

    need_deep = deep if deep is not None else (not hits["coco"] or not hits["tables"])
    if need_deep:
        hits["deep"] = True
        if not quiet:
            log("快速扫描没找全，转全盘受限深度扫描（可能 1--3 分钟，可 Ctrl-C 中止）")
        bases = []
        for drv in _DRIVES:
            root = drv + os.sep
            try:
                for t0 in os.listdir(root):
                    if any(b in t0.lower() for b in _BLOCK):
                        continue
                    p = os.path.join(root, t0)
                    if os.path.isdir(p):
                        bases.append(p)
            except OSError:
                continue
        collect(bases, min(maxdepth, 5), prune=False)

    for k in ("coco", "tables"):
        uniq = []
        for p in hits[k]:
            if p not in uniq:
                uniq.append(p)
        uniq.sort(key=lambda q: os.path.getmtime(q) if os.path.exists(q) else 0,
                  reverse=True)
        hits[k] = uniq

    if not quiet:
        log("扫描结果：COCO 候选 %d 个，tables 候选 %d 个" % (len(hits["coco"]),
                                                            len(hits["tables"])))
        for k in ("coco", "tables"):
            for p in hits[k][:8]:
                print("  %-6s %s" % (k, p))
    return hits


def _probe_data():
    tails = ["02_PaperData/20251102_MLLMGeneralizationEvaluation",
             "20251102_MLLMGeneralizationEvaluation"]
    for drive in ("G:", "E:", "D:", "F:", "C:", "H:"):
        for t in tails:
            p = os.path.join(drive + os.sep, t)
            if os.path.isdir(os.path.join(p, DET_DATASETS[0])):
                return p
    return ""


_COCO_SUB = ("VisDrone2019-DET-COCO", "UAVDT_COCO", "NWPU_VHR_10_COCO",
             "RSOD-COCO", "TGRS-HRRSD", "DOTA_1.5_COCO")


def _is_coco_root(p):
    """目录是否是 OriginData_COCO_format 那一层：其下某个数据集有 COCO 标注。"""
    if not p or not os.path.isdir(p):
        return False
    for sub in _COCO_SUB:
        if os.path.isfile(os.path.join(p, sub, "annotations", "instances_train.json")):
            return True
    # 子目录名与预期不同（例如带年份后缀）时，按结构再认一次
    try:
        for e in os.scandir(p):
            if not e.is_dir(follow_symlinks=False):
                continue
            if os.path.isfile(os.path.join(e.path, "annotations",
                                           "instances_train.json")):
                return True
    except OSError:
        pass
    return False


def _unwrap_coco(p):
    """允许用户把 R19_COCO 指到 OriginData_COCO_format 的**上一层**。"""
    if not p:
        return p
    if _is_coco_root(p):
        return p
    inner = os.path.join(p, "OriginData_COCO_format")
    if _is_coco_root(inner):
        return inner
    return p


def _probe_coco():
    """找 OriginData_COCO_format。

    顺序：数据根之下（本项目实际布局：COCO 与特征缓存在同一个 PaperData 目录）
    -> 各盘符的已知绝对路径 -> 受限深度扫描。
    """
    # 1) 数据根之下。这是拷贝数据时最常见的布局，优先命中。
    if DATA:
        for rel in ("OriginData_COCO_format",
                    os.path.join("01_ObjectDetection",
                                 "UAV_Object_Detection_Data",
                                 "OriginData_COCO_format")):
            p = os.path.join(DATA, rel)
            if _is_coco_root(p):
                return os.path.normpath(p)

    # 2) 绝对路径候选
    rels = [
        "01_DeepLearningData/01_ObjectDetection/UAV_Object_Detection_Data"
        "/OriginData_COCO_format",
        "02_PaperData/20251102_MLLMGeneralizationEvaluation/OriginData_COCO_format",
        "02_PaperData/OriginData_COCO_format",
        "OriginData_COCO_format",
    ]
    cands = [os.path.join(drv + os.sep, r) for drv in _DRIVES for r in rels]
    if DATA:
        up = os.path.dirname(os.path.normpath(DATA))
        cands += [os.path.join(DATA, "OriginData_COCO_format"),
                  os.path.join(up, "OriginData_COCO_format"),
                  os.path.join(up, "01_ObjectDetection",
                               "UAV_Object_Detection_Data",
                               "OriginData_COCO_format")]
    for p in cands:
        if _is_coco_root(p):
            return os.path.normpath(p)

    # 3) 兜底：受限深度扫描
    for p in scan_paths(quiet=True)["coco"]:
        if _is_coco_root(p):
            return os.path.normpath(p)
    return ""



# 代码包自带的表格目录：06_protocol_sensitivity/paper_tables/。
# 这是**相对本文件**的位置，随包分发、零配置，不依赖任何盘符。
_TABLES_IN_PKG = os.path.join(HERE, "paper_tables")
# r19_03 / r19_04 真正需要的三个输入表，缺一个就认为这个目录不完整
_TABLES_NEED = ("S10_Frechet_cross_dataset.csv",
                "S20.5_model_level_table.csv",
                "feature_space_metrics_summary_per_dataset.csv")


def _is_tables_dir(p):
    """目录里是否齐了那三个必需输入表。"""
    if not p or not os.path.isdir(p):
        return False
    return all(os.path.isfile(os.path.join(p, n)) for n in _TABLES_NEED)


def _rel_tables_candidates():
    """相对位置候选：包内 / 仓库根 / 当前目录，各取 paper_tables 与 06_protocol_sensitivity/paper_tables。"""
    out = []
    bases = [HERE, REPO, _TABLES_IN_PKG]
    try:
        out.append(os.getcwd())
    except OSError:
        pass
    for b in bases:
        out += [os.path.join(b, "paper_tables"),
                os.path.join(b, "06_protocol_sensitivity", "paper_tables"), b]
    seen, uniq = set(), []
    for p in out:
        k = os.path.normcase(os.path.normpath(p))
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


def _probe_tables():
    """找论文表格目录。

    顺序：``<包>/paper_tables``（相对 HERE，零配置）
    -> 开发机上的已知绝对路径 -> 受限深度扫描。
    """
    # 0) 几个相对位置都试一遍：包内、仓库根、当前工作目录
    for cand in _rel_tables_candidates():
        if _is_tables_dir(cand):
            return os.path.normpath(cand)

    # 1) 开发机上的已知绝对路径
    rels = ["F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析"
            "/08_Manuscript_latex_ISPRS/supporting_materials/tables",
            "E:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析"
            "/08_Manuscript_latex_ISPRS/supporting_materials/tables"]
    for p in rels:
        if _is_tables_dir(p):
            return os.path.normpath(p)

    # 2) 兜底扫描
    for p in scan_paths(quiet=True)["tables"]:
        if _is_tables_dir(p):
            return os.path.normpath(p)
    return ""




DATA = _first_dir([os.environ.get("R19_DATA"), _probe_data()])
FEAT_DET = _first_dir([os.environ.get("R19_FEAT_DET"),
                       os.path.join(DATA, "00_Result", "cache",
                                    "00_Step1_VFM_detection_extraction_features")])
_cls_base = os.path.join(DATA, "00_Result", "cache",
                         "00_Step1_VFM_classification_extraction_features")
_cls_rep = _cls_base + "_repaired"
# 三个缺陷 checkpoint 的修正版只存在于 _repaired，为平铺的 9 个 .npy；
# 其余 checkpoint 在同一目录里没有文件，所以两个目录都要读（见 cls_feat_path）
FEAT_CLS = _first_dir([os.environ.get("R19_FEAT_CLS"), _cls_rep, _cls_base])
FEAT_CLS_MAIN = _first_dir([_cls_base, _cls_rep])
_coco_env = _unwrap_coco(os.environ.get("R19_COCO"))
COCO = _first_dir([_coco_env, _probe_coco()])
TABLES = _first_dir([os.environ.get("R19_TABLES"), _probe_tables()])

OUT = os.environ.get("R19_OUT") or os.path.join(REPO, "06_protocol_sensitivity_out")
os.makedirs(OUT, exist_ok=True)

PATHS = {"DATA": DATA, "FEAT_DET": FEAT_DET, "FEAT_CLS": FEAT_CLS,
         "FEAT_CLS_MAIN": FEAT_CLS_MAIN, "COCO": COCO, "TABLES": TABLES,
         "OUT": OUT}


def set_out(path):
    """--out 覆盖输出目录。"""
    global OUT
    if path:
        OUT = os.path.normpath(path)
        os.makedirs(OUT, exist_ok=True)
        PATHS["OUT"] = OUT
    return OUT


def set_coco(path):
    global COCO
    if path:
        COCO = os.path.normpath(_unwrap_coco(path))
        PATHS["COCO"] = COCO
    return COCO


def set_tables(path):
    global TABLES
    if path:
        TABLES = os.path.normpath(path)
        PATHS["TABLES"] = TABLES
    return TABLES


def preflight(need=("DATA", "FEAT_DET", "OUT"), quiet=False):
    bad = [k for k in need if not PATHS.get(k)]
    if not quiet:
        for k, v in PATHS.items():
            flag = ""
            if not v:
                flag = "  <-- required" if k in need else "  <-- optional"
            print("  %-13s %s%s" % (k, v or "<missing>", flag))
        if not PATHS.get("COCO"):
            print("\n  COCO 未定位 -> r19_01 的 series/source 屏蔽会全部报 series_unavailable，"
                  "\n  r19_05 Part B 与 r19_06 也跑不了。这是**必需**路径，不是可选。"
                  "\n  先运行 `python r19_00_common.py --scan` 让脚本扫出候选目录，然后："
                  "\n    PowerShell : $env:R19_COCO='<候选目录>'"
                  "\n    bash       : export R19_COCO='<候选目录>'"
                  "\n  该目录下应能看到 VisDrone2019-DET-COCO / UAVDT_COCO 等子目录。")
        if PATHS.get("COCO"):
            found = [s for s in _COCO_SUB
                     if os.path.isfile(os.path.join(PATHS["COCO"], s, "annotations",
                                                    "instances_train.json"))]
            print("\n  COCO 下识别到 %d 个带标注的数据集目录：%s"
                  % (len(found), ", ".join(found) if found else "无"))
            if len(found) < 2:
                print("  识别到的少于 2 个，先确认 R19_COCO 指对了：该目录下应能看到"
                      "\n  UAVDT_COCO / VisDrone2019-DET-COCO / RSOD-COCO / NWPU_VHR_10_COCO"
                      " 各自带 annotations/instances_{train,val}.json。")
        if not PATHS.get("TABLES"):
            print("\n  TABLES 未定位 -> r19_03 / r19_04 无法运行（其余脚本不受影响）。"
                  "\n  先运行 `python r19_00_common.py --scan`，然后："
                  "\n    PowerShell : $env:R19_TABLES='<…/supporting_materials/tables>'"
                  "\n    bash       : export R19_TABLES='<…/supporting_materials/tables>'"
                  "\n  该目录下应有 S13.4_retrieval_evaluation.csv、S20.5_model_level_table.csv。")
    if bad and not quiet:
        print("\n缺少必需路径：%s" % ", ".join(bad))
    return not bad


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def load_repo_module(relpath, tag="ext"):
    """按文件路径加载仓库根下的模块，加载期间把仓库根放进 sys.path 并切到该目录。

    论文的 ``00_Step1_VFM_*_extraction_features.py`` 在**模块级**执行
    ``from libraries.RSP.rsp_model import init_rsp_model``。若直接 exec_module，
    ``sys.path[0]`` 是调用脚本所在目录（06_protocol_sensitivity/），``libraries`` 不可见，
    于是抛 ModuleNotFoundError。这里显式补上，失败时给可执行的建议而不是裸 traceback。
    """
    p = os.path.join(PROJECT_ROOT, relpath)
    if not os.path.isfile(p):
        log("  未找到 %s（%s 需要它），跳过" % (relpath, tag))
        return None
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    # 仓库里有几处历史遗留的非包相对导入：libraries/satmae_pp.py 第 15 行写的是
    #   from util.pos_embed import get_2d_sincos_pos_embed
    # 而 util 实际位于 libraries/SelectiveMAE/util/。原提取脚本是靠 PYTHONPATH 或
    # IDE 配置才跑通的，这里显式补上（挂到 sys.path 末尾，避免遮蔽仓库自己的同名包）。
    for _rel in ('libraries', 'libraries/SelectiveMAE', 'libraries/MTP',
                 'libraries/RSP', 'models', 'utils'):
        _q = os.path.join(PROJECT_ROOT, _rel)
        if os.path.isdir(_q) and _q not in sys.path:
            sys.path.append(_q)
    old = os.getcwd()
    try:
        os.chdir(PROJECT_ROOT)
        spec = importlib.util.spec_from_file_location(tag, p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except ModuleNotFoundError as e:
        log("  无法导入 %s：缺少依赖 %r" % (relpath, getattr(e, "name", e)))
        log("  该脚本在模块级 import 仓库内的包（如 libraries.*），"
            "请确认仓库根 %s 下有完整目录。" % REPO)
        log("  只想产出预期配置可改用 --dry-run。")
        return None
    except Exception as e:                                        # noqa: BLE001
        log("  导入 %s 失败：%s: %s" % (relpath, type(e).__name__, e))
        log("  只想产出预期配置可改用 --dry-run。")
        return None
    finally:
        os.chdir(old)


# ---------------------------------------------------------------- 行序
def set_order(order):
    global ORDER
    if order in ("listdir", "sorted"):
        ORDER = order
    return ORDER


def list_images_like_extraction(cls_dir, order=None):
    """复刻原始提取脚本的类内文件顺序。

    原始脚本用的是 ``os.listdir``（未排序）。Windows NTFS 的 listdir 顺序通常是
    目录项哈希序，与 ``sorted`` 不同，所以这里默认不做任何排序。
    ``order='sorted'`` 只在排查"指标对不上"时用于诊断。
    """
    if not os.path.isdir(cls_dir):
        return []
    mode = order or ORDER
    names = os.listdir(cls_dir)
    if mode == "sorted":
        names = sorted(names)
    return [f for f in names if f.lower().endswith(IMAGE_EXT)]


def scan_split(dataset, split, order=None):
    """``<dataset>/<split>/<class>/*.jpg`` -> {class: [fname, ...]}。

    类名按 ``sorted``（分类提取脚本对类名排序），类内按 ``order`` 决定。
    目标级提取脚本对类名不排序，但每个类写一个 ``.npy``，类间顺序不影响行序，
    所以这里统一用 sorted 不影响正确性。
    """
    root = os.path.join(DATA, dataset, split)
    if not os.path.isdir(root):
        return {}
    out = {}
    for cls in sorted(d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))):
        out[cls] = list_images_like_extraction(os.path.join(root, cls), order)
    return out


def scan_class_dataset(dataset, order=None):
    """平铺分类数据集 ``<dataset>/<class>/*.jpg`` -> (class_names, {class: [f]})。

    ``class_names`` 必须 ``sorted``：分类提取脚本用
    ``sorted([d for d in os.listdir(...) if isdir])``，标签是枚举序号。
    """
    root = os.path.join(DATA, dataset)
    if not os.path.isdir(root):
        return [], {}
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d)))
    files = {c: list_images_like_extraction(os.path.join(root, c), order)
             for c in classes}
    return classes, files


def cls_feat_path(model, dataset):
    """图像级特征文件：优先 ``_repaired``，否则主目录。"""
    name = "%s_%s_feat.npy" % (model, dataset)
    for root in (FEAT_CLS, FEAT_CLS_MAIN, FEAT_CLS and FEAT_CLS + "_repaired",
                 FEAT_CLS and FEAT_CLS.replace("_repaired", "")):
        if not root:
            continue
        p = os.path.join(root, name)
        if os.path.isfile(p):
            return p
    return ""


# ---------------------------------------------------------------- 名字
_SRC = re.compile(r"^(?P<src>.+)_(?P<obj>\d+)$")


def source_of(fname):
    """``1472_217549.jpg`` -> ``1472``；退化时返回整个 stem。"""
    stem = os.path.splitext(os.path.basename(fname))[0]
    m = _SRC.match(stem)
    return m.group("src") if m else stem


def series_of(fname):
    """采集序列：``0000002_00005_d_0000014.jpg`` -> ``0000002``（VisDrone），
    ``M0101_000005.jpg`` -> ``M0101``（UAVDT）。"""
    stem = os.path.splitext(os.path.basename(fname))[0]
    return stem.split("_")[0]


def coco_name(dataset):
    base = dataset.replace("_cropped_objects_224", "")
    cands = [base, base + "_COCO", base + "-COCO",
             base.replace("-", "_"), base.replace("-", "_") + "_COCO",
             base.replace("-", "_") + "-COCO",
             base.replace("_VHR-10", "_VHR_10"),
             base.replace("_VHR-10", "_VHR_10") + "_COCO",
             base.replace("NWPU_VHR-10", "NWPU_VHR_10") + "_COCO"]
    for cand in cands:
        if cand and os.path.isdir(os.path.join(COCO, cand)):
            return cand
    return ""


def coco_image_map(dataset, split):
    """COCO ``image_id`` -> 原始文件名 stem。取不到返回 ``{}``，绝不猜。

    裁剪文件名保留了 COCO 的 image_id，但丢掉了原始文件名；视频/序列前缀在
    原始文件名里。只有这张表能把两者接回去。
    """
    name = coco_name(dataset)
    if not name:
        return {}
    ann = os.path.join(COCO, name, "annotations")
    stem = split.split("_")[0]
    for fn in ("instances_%s.json" % stem, "instances_%s_images.json" % stem):
        p = os.path.join(ann, fn)
        if not os.path.isfile(p):
            continue
        try:
            j = read_json(p)
        except Exception:                                        # noqa: BLE001
            continue
        return {str(im["id"]):
                os.path.splitext(os.path.basename(im.get("file_name", "")))[0]
                for im in j.get("images", [])}
    return {}


def coco_series_map(dataset, split):
    return {k: series_of(v) for k, v in coco_image_map(dataset, split).items()}


def grouping_unit(dataset):
    """该数据集的屏蔽/重抽样单位。

    ``series``        有采集序列（VisDrone 视频、UAVDT 序列）
    ``source_image``  静态切片数据集，单位退化为源影像 id（NWPU / RSOD）
    ``series_unavailable`` 无 COCO 影像清单（DOTA-v2.0 / TGRS-HRRSD）
    """
    if dataset in NO_IMAGE_MAP:
        return KEY_FAILURE_CODE.get(dataset, "series_unavailable")
    if dataset in SEQUENCE_DATASETS:
        return "series"
    return "source_image"


# 键失效的**原因码**。三种原因必须分开写，混成一个 "unavailable" 会让读者以为
# 三者的可信度相同：
#   annotation_version_mismatch  DOTA-v2.0：COCO 目录里只有 1.5 版标注
#   annotation_format_unsupported TGRS-HRRSD：VOC/XML，没有 images 数组
#   join_fails                    RSOD：标注在，但裁剪标识符无法与之对齐
KEY_FAILURE_CODE = {
    "DOTA-v2.0_cropped_objects_224": "annotation_version_mismatch",
    "TGRS-HRRSD_cropped_objects_224": "annotation_format_unsupported",
    "RSOD_cropped_objects_224": "join_fails",
}

KEY_GATE_JOIN_RATE = 0.99      # 裁剪标识符能回溯到源影像的比例下限
KEY_GATE_COUNT_MATCH = 0.95    # 逐标注裁剪数据集：裁剪数==标注数 的源图比例下限


def join_audit(dataset):
    """逐 split 的序列键验收记录。

    三个量：
      join_rate    裁剪文件名里的 id 能在 COCO ``images`` 里解析的比例
      n_ids        参与比对的唯一裁剪 id 数
      count_match  逐标注裁剪数据集上，"该源图的裁剪数 == 该图的标注数" 的源图占比

    为什么两个量都要：
      ``join_rate`` 是**必要条件**（id 都解析不出来，键一定错）；
      ``count_match`` 是**充分性证据**（UAVDT/VisDrone 逐图裁剪数与标注数完全一致，
      这才证明 id↔源图的对应是精确的，而不是恰好都能解析）。
      NWPU-VHR-10 不是逐标注裁剪，count_match 天然很低（约 0.09），
      不能拿它否决 NWPU，所以闸门只用 join_rate，count_match 作为正面证据报出。

    返回 ``(rows, verdict)``；verdict = {"key_available", "series_key_valid", "code"}。
    没有 annotations 数组（只有精简索引）时 count_match 记 ``n/a``，
    闸门退化为"仅用 join_rate"。
    """
    import collections
    rows = []
    key_available = False
    worst_join = 1.0
    worst_cm = 1.0
    cm_seen = False
    for split in SPLITS:
        sc = scan_split(dataset, split)
        if not sc:
            continue
        img_map = coco_image_map(dataset, split)
        ann_cnt = _annotation_counts(dataset, split)
        key_available = key_available or bool(img_map)
        crops = [f for v in sc.values() for f in v]
        ids = [source_of(f) for f in crops]
        n_crops = len(crops)
        n_ids = len(set(ids))
        if img_map:
            hit = [i for i in ids if i in img_map]
            join_rate = len(hit) / max(n_crops, 1)
        else:
            hit = []
            join_rate = 0.0
        # 每个源图上的裁剪数
        per_src = collections.Counter(img_map.get(i, "") for i in ids if i in img_map)
        if ann_cnt:
            srcs = [s for s in per_src if s]
            ok = sum(1 for s in srcs if per_src[s] == ann_cnt.get(s, -1))
            count_match = ok / max(len(srcs), 1)
            n_src_ann = len(ann_cnt)
            cm_seen = True
            worst_cm = min(worst_cm, count_match)
        else:
            count_match = "n/a"
            n_src_ann = "n/a"
        worst_join = min(worst_join, join_rate)
        rows.append({"dataset": dataset, "split": split, "n_crops": n_crops,
                     "n_ids": n_ids, "join_rate": join_rate,
                     "n_src_with_annotations": n_src_ann,
                     "count_match": count_match,
                     "key_available": bool(img_map),
                     "series_key_valid": "", "note": ""})
    if dataset in NO_IMAGE_MAP:
        valid, code = False, KEY_FAILURE_CODE.get(dataset, "series_unavailable")
        note = NO_IMAGE_MAP[dataset]
    elif not key_available:
        valid, code = False, "no_annotations"
        note = "找不到 COCO images 数组"
    elif dataset in SEQUENCE_DATASETS:
        valid = (worst_join >= KEY_GATE_JOIN_RATE
                 and (not cm_seen or worst_cm >= KEY_GATE_COUNT_MATCH))
        code = "ok" if valid else "join_fails"
        note = ("逐标注裁剪：裁剪数==标注数 的源图占比最低 %.3f，join_rate 最低 %.3f"
                % (worst_cm if cm_seen else float('nan'), worst_join))
    else:
        valid = worst_join >= KEY_GATE_JOIN_RATE
        code = "ok" if valid else "join_fails"
        note = ("非逐标注裁剪（count_match 天然偏低，不作否决依据）："
                "join_rate 最低 %.3f" % worst_join)
    for r in rows:
        r["series_key_valid"] = bool(valid)
        r["note"] = note
    return rows, {"key_available": key_available, "series_key_valid": bool(valid),
                  "code": code}


def _annotation_counts(dataset, split):
    """image stem -> 标注框数。取不到（只有精简索引）返回 ``{}``。"""
    name = coco_name(dataset)
    if not name:
        return {}
    ann = os.path.join(COCO, name, "annotations")
    stem = split.split("_")[0]
    counts = {}
    # instances_<split>.json 里有 annotations 数组；*_images.json 只有 images
    for fn in ("instances_%s.json" % stem, "instances_%s_images.json" % stem):
        p = os.path.join(ann, fn)
        if not os.path.isfile(p):
            continue
        try:
            j = read_json(p)
        except Exception:                                         # noqa: BLE001
            continue
        imgs = j.get("images", [])
        anns = j.get("annotations")
        if anns is None:
            return {}
        id2stem = {str(im["id"]): os.path.splitext(
            os.path.basename(im.get("file_name", "")))[0] for im in imgs}
        for a in anns:
            st = id2stem.get(str(a.get("image_id")))
            if st is None:
                continue
            counts[st] = counts.get(st, 0) + 1
        return counts
    return {}


# ------------------------------------------------------- chance 水平（精确）
def _harmonic(N):
    """H_N，N 可达 1e5，用 log 近似 + 小项校准不足 1e-15 相对误差。

    N <= 20000 走精确累加；更大时用 H_N = ln N + gamma + 1/(2N) - 1/(12N^2)。
    """
    if N <= 0:
        return 0.0
    if N <= 20000:
        return float(np.sum(1.0 / np.arange(1, N + 1, dtype=np.float64)))
    return float(math.log(N) + 0.5772156649015329 + 1.0 / (2 * N)
                 - 1.0 / (12.0 * N * N))


def expected_R_at_k(N, r, k):
    """随机排序下 Recall@k 的精确期望 = 1 - C(N-r,k)/C(N,k)。"""
    if N <= 0 or r <= 0:
        return 0.0
    if k >= N or N - r < k:
        return 1.0
    log_ratio = (math.lgamma(N - r + 1) - math.lgamma(N - r - k + 1)
                 - math.lgamma(N + 1) + math.lgamma(N - k + 1))
    return 1.0 - math.exp(log_ratio)


def expected_AP(N, r):
    """随机排序下 AP 的精确期望 (H_N + (r-1)/(N-1)(N-H_N)) / N。

    见模块 docstring 的推导。r=N 返回 1，r=1 返回 H_N/N，两端都对。
    """
    if N <= 0 or r <= 0:
        return 0.0
    if N == 1:
        return 1.0
    H = _harmonic(N)
    return float((H + (r - 1.0) / (N - 1.0) * (N - H)) / N)


def expected_AP_legacy(N, r):
    """r00_common/r01 用的旧式 (r+1)/(N+1)。**不是随机排序的 AP 期望**。

    仅用于与 05_source_context_readout 的 chance_mAP 对账；新表一律用 ``expected_AP``。
    """
    if N <= 0 or r <= 0:
        return 0.0
    return (r + 1.0) / (N + 1.0)


def average_precision(rel_sorted):
    rel = np.asarray(rel_sorted, dtype=np.float64)
    if rel.size == 0 or rel.sum() == 0:
        return 0.0
    tp = np.cumsum(rel)
    prec = tp / np.arange(1, rel.size + 1)
    return float((prec * rel).sum() / rel.sum())


def first_hit(rel_sorted, k):
    return bool(np.flatnonzero(np.asarray(rel_sorted)[:k]).size)


# ---------------------------------------------------------------- 指标
def pca_metrics(X):
    """z 标准化后相关矩阵的 R1 / R3 / H_var（与论文口径一致）。"""
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    C = (Z.T @ Z) / max(Z.shape[0] - 1, 1)
    lam = np.linalg.eigvalsh(C)[::-1]
    lam = np.clip(lam, 1e-12, None)
    p = lam / lam.sum()
    r1 = float(p[0])
    r3 = float(p[:3].sum()) if p.size >= 3 else 1.0
    hvar = float(-(p * np.log(p)).sum())
    return r1, r3, hvar


def _l2(A):
    A = np.asarray(A, dtype=np.float32)
    return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)


def knn_top1(Xtr, ytr, Xte, yte, k=5, T=0.07):
    """cosine k-NN + 温度加权投票，Top-1（百分数）。与论文 07_Step2_01 同协议。"""
    Xtr, Xte = _l2(Xtr), _l2(Xte)
    ytr = np.asarray(ytr)
    yte = np.asarray(yte)
    if Xtr.shape[0] == 0 or Xte.shape[0] == 0:
        return float("nan")
    S = Xte @ Xtr.T
    k = int(min(k, S.shape[1]))
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rows = np.arange(S.shape[0])[:, None]
    sim = S[rows, idx]
    w = np.exp((sim - sim.max(axis=1, keepdims=True)) / T)
    lab = ytr[idx]
    pred = np.empty(S.shape[0], dtype=object)
    for i in range(S.shape[0]):
        acc = {}
        for c, ww in zip(lab[i], w[i]):
            acc[c] = acc.get(c, 0.0) + float(ww)
        pred[i] = max(acc, key=acc.get)
    return float(100.0 * np.mean(pred == yte))


def nmi(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    u, inv = np.unique(y_true, return_inverse=True)
    v, inv2 = np.unique(y_pred, return_inverse=True)
    C = np.zeros((u.size, v.size))
    np.add.at(C, (inv, inv2), 1)
    n = C.sum()
    if n == 0:
        return 0.0
    pij = C / n
    pi = pij.sum(1); pj = pij.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mi = np.nansum(pij * (np.log(pij) - np.log(pi[:, None]) - np.log(pj[None, :])))
        hi = -np.nansum(pi * np.log(pi)); hj = -np.nansum(pj * np.log(pj))
    den = 0.5 * (hi + hj)
    return float(max(mi, 0.0) / den) if den > 0 else 0.0


def ari(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    u, inv = np.unique(y_true, return_inverse=True)
    v, inv2 = np.unique(y_pred, return_inverse=True)
    C = np.zeros((u.size, v.size))
    np.add.at(C, (inv, inv2), 1)

    def comb2(x):
        return x * (x - 1) / 2.0
    sij = comb2(C).sum(); si = comb2(C.sum(1)).sum(); sj = comb2(C.sum(0)).sum()
    n = C.sum(); tot = comb2(n)
    exp = si * sj / tot if tot else 0.0
    mx = 0.5 * (si + sj)
    return float((sij - exp) / (mx - exp)) if mx != exp else 0.0


def spearman(x, y):
    """Spearman rho 与双侧 p（t 近似，与 scipy.stats.spearmanr 默认一致）。"""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return float("nan"), float("nan")
    rx = _rankdata(x); ry = _rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    den = math.sqrt(float((rx * rx).sum() * (ry * ry).sum()))
    if den == 0:
        return float("nan"), float("nan")
    rho = float((rx * ry).sum() / den)
    rho = max(-1.0, min(1.0, rho))
    if abs(rho) >= 1.0:
        return rho, 0.0
    df = n - 2
    t = rho * math.sqrt(df / max(1e-300, 1.0 - rho * rho))
    p = float(2.0 * _t_sf(abs(t), df))
    return rho, p


def _rankdata(x):
    """平均秩（处理并列），与 scipy.stats.rankdata('average') 一致。"""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    xs = x[order]
    i = 0
    while i < xs.size:
        j = i
        while j + 1 < xs.size and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def _t_sf(t, df):
    """Student-t 右尾概率。用 scipy 存在则用 scipy，否则用 incomplete beta。"""
    try:
        from scipy import stats
        return float(stats.t.sf(t, df))
    except Exception:                                            # noqa: BLE001
        return float(_betainc_reg(0.5 * df, 0.5, df / (df + t * t)) * 0.5)


def _betainc_reg(a, b, x):
    """正则化不完全 beta 函数 I_x(a,b)（连分式，Numerical Recipes betacf）。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
             + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbeta) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbeta) * _betacf(b, a, 1.0 - x) / b


def _betacf(a, b, x, itmax=300, eps=3e-16):
    qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def bh_fdr(pvals):
    """Benjamini-Hochberg 调整后 q 值，保持输入顺序；NaN 原样返回。"""
    p = np.asarray(pvals, dtype=np.float64)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return q
    idx = np.flatnonzero(ok)
    pv = p[idx]
    order = np.argsort(pv)
    m = pv.size
    ranked = pv[order] * m / (np.arange(m) + 1.0)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(ranked, 0.0, 1.0)
    q[idx] = out
    return q


def kendall_tau(x, y):
    """Kendall tau-b，O(n^2)，n<=200 够用。"""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 3:
        return float("nan")
    conc = disc = tx = ty = 0
    for i in range(n - 1):
        dx = x[i + 1:] - x[i]
        dy = y[i + 1:] - y[i]
        s = np.sign(dx) * np.sign(dy)
        conc += int((s > 0).sum()); disc += int((s < 0).sum())
        tx += int(((dx == 0) & (dy != 0)).sum())
        ty += int(((dy == 0) & (dx != 0)).sum())
        both = int(((dx == 0) & (dy == 0)).sum())
        tx += both * 0
    n0 = n * (n - 1) / 2.0
    den = math.sqrt((n0 - tx) * (n0 - ty))
    return float((conc - disc) / den) if den > 0 else float("nan")


# ---------------------------------------------------------------- bootstrap
def bootstrap_ci(values, n_boot=1000, seed=20261119, stat=np.mean, alpha=0.05):
    """百分位 bootstrap。``values`` 必须**已经是重抽样单位上的一个值**。

    也就是说：调用方先把查询级指标按采集序列（或源影像）聚合成一个数，
    再把这些数交给本函数。**绝不在这里对查询级样本重抽**，那会把同一段视频的
    帧当成独立样本，把 CI 做窄。
    """
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if v.size < 2:
        return float("nan"), float("nan"), float("nan"), int(v.size)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, v.size, size=(n_boot, v.size))
    boots = np.array([stat(v[i]) for i in idx])
    lo = float(np.percentile(boots, 100 * alpha / 2))
    hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return lo, hi, float(stat(v)), int(v.size)


# ---------------------------------------------------------------- IO
def write_csv(path, rows, keys=None):
    """utf-8-sig + CRLF，浮点保留 6 位。字符串（含 'n/a'）原样写出。"""
    if not rows:
        log("  (no rows for %s)" % os.path.basename(path))
        return
    keys = keys or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\r\n",
                           extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in r.items()})
    log("  wrote %s (%d rows)" % (os.path.basename(path), len(rows)))


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_csv_num(path):
    """读 CSV 并把能转成数的字段转成 float/int，其余保留字符串。"""
    return [{k: _to_num(v) for k, v in r.items()} for r in read_csv(path)]


def _to_num(v):
    if v is None:
        return v
    s = str(v).strip()
    if s == "" or s.lower() == "n/a" or s.lower() == "nan":
        return s
    try:
        return float(s)
    except Exception:                                            # noqa: BLE001
        return s


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)
    log("  wrote %s" % os.path.basename(path))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def pct(v, nd=2):
    """比例 -> 百分点字符串，无法计算时 n/a。"""
    try:
        f = float(v)
    except Exception:                                            # noqa: BLE001
        return "n/a"
    if not np.isfinite(f):
        return "n/a"
    return ("%." + str(nd) + "f") % (100.0 * f)


# ---------------------------------------------------------------- TeX
# 非 ASCII 的西欧重音符先转成 LaTeX 命令。不处理这一层的话，
# "Fréchet" 在 T1/cmr 下会报 "Missing character: There is no é"，
# 而且 pdflatex 不会因此失败，只会在 PDF 里静默丢字。
TEX_ACCENTS = [("á", r"\'a"), ("à", r"\`a"), ("â", r"\^a"), ("ä", r'\"a'),
               ("ã", r"\~a"), ("å", r"\r{a}"), ("é", r"\'e"), ("è", r"\`e"),
               ("ê", r"\^e"), ("ë", r'\"e'), ("í", r"\'i"), ("ì", r"\`i"),
               ("î", r"\^i"), ("ï", r'\"i'), ("ó", r"\'o"), ("ò", r"\`o"),
               ("ô", r"\^o"), ("ö", r'\"o'), ("õ", r"\~o"), ("ú", r"\'u"),
               ("ù", r"\`u"), ("û", r"\^u"), ("ü", r'\"u'), ("ñ", r"\~n"),
               ("ç", r"\c{c}"), ("ß", r"\ss{}"), ("ø", r"\o{}"),
               ("Á", r"\'A"), ("É", r"\'E"), ("Ö", r'\"O'), ("Ü", r'\"U')]

TEX_SPECIAL = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
               ("$", r"\$"), ("#", r"\#"), ("_", r"\_"),
               ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
               ("^", r"\textasciicircum{}")]


def tex_accents(s):
    """只把非 ASCII 重音符换成 LaTeX 命令，其余（含 $ \\ 等）原样保留。

    用于表注这类需要保留 LaTeX 命令、但不能出现非 ASCII 的地方。
    """
    t = str(s)
    for a, b in TEX_ACCENTS:
        t = t.replace(a, b)
    return t


def tex_esc(s):
    """把任意字符串变成安全的 tabular 单元内容。

    顺序要紧：**先转义特殊字符，再换重音符**。反过来做的话，重音符生成的
    ``\\'e`` 里的反斜杠会被当成裸反斜杠再转义一次，变成
    ``\\textbackslash{}'e``，PDF 里就是一行乱码。
    """
    t = str(s)
    for a, b in TEX_SPECIAL:
        t = t.replace(a, b)
    return tex_accents(t)


def tex_num(v, nd=4):
    """数值格式化：保留 nd 位，缺失写 n/a。"""
    try:
        f = float(v)
    except Exception:                                            # noqa: BLE001
        return "n/a"
    if not np.isfinite(f):
        return "n/a"
    return ("%." + str(nd) + "f") % f


def write_tex(path, header, rows, colspec=None, caption="", label="",
              note="", footnotesize=True, aligns=None, caption_raw=False,
              header_raw=False):
    """写一个可直接 ``\\input`` 的 booktabs ``table`` 浮动体。

    约定（全包一致）
    ----------------
    * 只依赖 ``booktabs``（``\\toprule/\\midrule/\\bottomrule``），不用 ``tabularx``
      也不用 ``siunitx``，所以任何 elsarticle 文档 ``\\usepackage{booktabs}`` 就能编译。
    * 输出**完整** ``table`` 浮动体（``\\begin{table}[t]`` ... ``\\end{table}``），
      表注用 ``\\footnotesize`` 与 ``\\begin{tablenotes}``-free 的手写小字段落，
      避免依赖 ``threeparttable``。
    * 表头与单元内容默认全部经 ``tex_esc`` 转义，``%  &  #  _`` 不会漏出去；
      需要公式时显式传 ``header_raw=True``（表头原样）/ ``caption_raw=True`` /
      表注本身始终按原样写（只做重音符替换）。
    * ``p{}`` 列宽单位是 cm。
    """
    ncol = len(header)
    if colspec is None:
        colspec = "l" + "r" * (ncol - 1)
    lines = []
    lines.append("% generated by 06_protocol_sensitivity -- requires \\usepackage{booktabs}")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    if footnotesize:
        # 列数多时 \footnotesize 仍会超 \linewidth。这里按列数降到 \scriptsize，
# 并同时把列间距收到 3pt，两者都在 booktabs 之外不需要任何宏包。
        lines.append("\\scriptsize" if ncol >= 9 else "\\footnotesize")
    if caption:
        lines.append("\\caption{%s}" % (caption if caption_raw else tex_esc(caption)))
    if label:
        lines.append("\\label{%s}" % label)
    if ncol >= 9:
        # 宽表：默认 6pt 的列间距会把表挤出 \linewidth，收窄到 3pt
        lines.append("\\setlength{\\tabcolsep}{3pt}")
    lines.append("\\begin{tabular}{%s}" % colspec)
    lines.append("\\toprule")
    # header_raw=True 时表头按原样写（允许 $\\sigma^2$ 这类公式），
    # 否则一律转义。caption 与 note 各有自己的开关，三者互不影响。
    hdr = list(header) if header_raw else [tex_esc(h) for h in header]
    lines.append(" & ".join(hdr) + " \\\\")
    lines.append("\\midrule")
    for i, r in enumerate(rows):
        if isinstance(r, dict):
            cells = [r.get(h, "") for h in header]
        else:
            cells = list(r)
        if cells and str(cells[0]).startswith("__MID__"):
            lines.append("\\midrule")
            cells = cells[1:]
        out = []
        for c in cells:
            if isinstance(c, float):
                out.append(tex_num(c))
            else:
                out.append(tex_esc(c))
        lines.append(" & ".join(out) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if note:
        lines.append("")
        lines.append("\\vspace{2pt}\\parbox{\\linewidth}{\\scriptsize %s}"
                     % tex_accents(note))
    lines.append("\\end{table}")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    log("  wrote %s" % os.path.basename(path))


def run_step(fn):
    try:
        return fn() or 0
    except KeyboardInterrupt:
        log("interrupted")
        return 130
    except Exception:                                            # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 1


# ---------------------------------------------------------------- 自检
def _selftest_chance():
    """核对 chance 公式：精确式 vs 粗暴 Monte Carlo vs 旧式。"""
    log("chance 公式自检（E[AP] 与 E[Recall@1]）")
    rng = np.random.default_rng(20261119)
    print("  %6s %5s %12s %12s %12s" % ("N", "r", "MC", "exact", "legacy"))
    for N, r in ((20, 1), (20, 4), (100, 1), (100, 5)):
        lab = np.zeros(N, dtype=np.int8); lab[:r] = 1
        trials = 20000
        acc = np.empty(trials)
        for i in range(trials):
            p = rng.permutation(lab)
            ranks = np.flatnonzero(p) + 1
            acc[i] = float(np.mean(np.arange(1, r + 1) / ranks))
        print("  %6d %5d %12.5f %12.5f %12.5f"
              % (N, r, acc.mean(), expected_AP(N, r), expected_AP_legacy(N, r)))
    print("  R@1: N=100,r=3 exact=%.4f  (r/N=%.4f)"
          % (expected_R_at_k(100, 3, 1), 3 / 100.0))
    print("  旧式 (r+1)/(N+1) 系统性低于真实机会水平 1.5--2.6 倍，新表一律用精确式。")


P = "Power" + "Shell"


def main():
    if "--scan" in sys.argv[1:]:
        print("06_protocol_sensitivity path scan")
        deep = True if "--deep" in sys.argv[1:] else (
            False if "--no-deep" in sys.argv[1:] else None)
        preflight(quiet=True)
        hits = scan_paths(deep=deep)
        print("\n" + "-" * 70)
        if hits["coco"]:
            print("  COCO 标注根（已找到 %d 个，最新的排前面）：" % len(hits["coco"]))
            for p in hits["coco"][:5]:
                print("    %s" % p)
            print("")
            print("  %s : $env:R19_COCO='%s'" % (P, hits["coco"][0]))
            print("  bash       : export R19_COCO='%s'" % hits["coco"][0])
        else:
            print("  没有找到 COCO 标注根，而且已经扫过%s。" %
                  ("全盘" if hits["deep"] else "关键词目录"))
            print("")
            print("  这不是脚本的问题：这批标注通常跟原始检测影像放在一起，")
            print("  很少有人一起拷到新机器上。没有它 r19_01 只能算未屏蔽分数——")
            print("  series / source 条件全部 series_unavailable，")
            print("  UAVDT 那条 0.851 -> 0.397 的主结果复现不出来。")
            print("")
            print("  解决：从生成特征的那台机器拷这四个目录（共约 83 MB），放到任意位置，")
            print("  再把它们的上一级目录设为 R19_COCO：")
            print("    <R19_COCO>/VisDrone2019-DET-COCO/annotations/instances_{train,val}.json")
            print("    <R19_COCO>/UAVDT_COCO/annotations/instances_{train,val}.json")
            print("    <R19_COCO>/RSOD-COCO/annotations/instances_{train,val}.json")
            print("    <R19_COCO>/NWPU_VHR_10_COCO/annotations/instances_{train,val}.json")
            print("  只要 annotations 里的两个 json，不要影像。")
        if hits["tables"]:
            print("")
            print("  论文表格目录（已找到 %d 个）：" % len(hits["tables"]))
            for p in hits["tables"][:5]:
                print("    %s" % p)
            print("  %s : $env:R19_TABLES='%s'" % (P, hits["tables"][0]))
            print("  bash       : export R19_TABLES='%s'" % hits["tables"][0])
        else:
            print("")
            print("  没有找到 supporting_materials/tables——只影响 r19_03 与 r19_04，")
            print("  不影响 r19_01 / r19_02 / r19_05 / r19_06。若要做方差与关联复算，")
            print("  把论文目录下的 supporting_materials/tables 整个拷过来（几 MB）即可。")
        print("-" * 70)
        return 0
    print("06_protocol_sensitivity paths (R19_*)")
    ok = preflight()
    _selftest_chance()
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(run_step(main))
