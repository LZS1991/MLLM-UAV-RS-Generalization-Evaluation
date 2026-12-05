#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r00_common.py -- 05_source_context_readout 的共享底座

三项补充分析
------------
r01  same-source / same-series masked retrieval rescoring
r02  context-window and target-scale control experiment
r03  readout audit: class token vs patch mean, and the MTP architecture check

路径
----
优先读仓库自带的 ``utils/config.py``；取不到时按盘符探测。所有路径都可用环境变量覆盖，
换一台机器只需设其中一项，不必改代码。

    R17_DATA     含 ``*_cropped_objects_224`` 的数据根目录
    R17_FEAT_DET 目标裁剪特征缓存根目录
    R17_FEAT_CLS 图像级特征缓存根目录（*_repaired 优先）
    R17_COCO     原始 COCO 格式检测数据根目录（r02 需要）
    R17_OUT      结果目录

对外接口
--------
    PATHS, OUT
    scan_split(dataset, split)            -> {class: [filename, ...]}
    source_of(fname) / series_of(fname, file_index)
    expected_R_at_k(N, n, k) / expected_AP(N, n)
    average_precision(rel_in_rank_order)
    pca_metrics(X)                        -> (R1, R3, H_var)
    knn_top1(Xtr, ytr, Xte, yte, k)       -> mean, std
    nmi(y_true, y_pred) / ari(...)
    write_csv / write_json / log
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(REPO)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# The repository's own loader chain needs three sub-packages on sys.path.
# ``models/torch_model.py`` imports ``libraries/satmae_pp.py`` at module level,
# and that file does ``from util.pos_embed import ...``.  The ``util`` package
# lives in ``libraries/SelectiveMAE/util``, so unless that folder is on the path
# the import fails with ``ModuleNotFoundError: No module named 'util'`` before
# any model is built.  The published scripts relied on the working directory
# being the repository root or on an earlier import having side effects; these
# injections make the dependency explicit instead of accidental.
for _sub in ("libraries", os.path.join("libraries", "SelectiveMAE"),
             os.path.join("libraries", "MTP"), "models"):
    _p = os.path.join(PROJECT_ROOT, _sub)
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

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

# 三个目标级特征由缺陷加载器生成，主稿已撤除其目标级证据
DEFECTIVE = ("GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA")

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


# ---------------------------------------------------------------- paths
def _from_config():
    try:
        from utils.config import Config
        c = Config()
        return {
            "DATA": getattr(c, "DATASET_DIR", ""),
            "FEAT_DET": getattr(c, "vfm_feature_cache_dir_det", ""),
            "FEAT_CLS": getattr(c, "vfm_feature_cache_dir_cls", ""),
        }
    except Exception as e:                                        # noqa: BLE001
        log("utils/config.py unavailable (%s: %s), falling back to probing"
            % (type(e).__name__, e))
        return {}


def _first_dir(cands):
    for p in cands:
        if p and os.path.isdir(p):
            return os.path.normpath(p)
    return ""


def _probe_data():
    """Locate the directory that holds the *_cropped_objects_224 folders."""
    tails = ["02_PaperData/20251102_MLLMGeneralizationEvaluation",
             "20251102_MLLMGeneralizationEvaluation"]
    for drive in ("G:", "E:", "D:", "F:", "C:", "H:"):
        for t in tails:
            p = os.path.join(drive + os.sep, t)
            if os.path.isdir(os.path.join(p, DET_DATASETS[0])):
                return p
    return ""


def _probe_coco():
    """Locate the COCO-format source annotations.

    Two layouts occur in practice: everything under
    ``.../UAV_Object_Detection_Data/OriginData_COCO_format``, or the per-dataset
    folders placed directly somewhere on a data drive.  Both are probed on every
    drive, and ``R17_COCO`` overrides both.
    """
    rels = [
        "01_DeepLearningData/01_ObjectDetection/UAV_Object_Detection_Data/OriginData_COCO_format",
        "02_PaperData/20251102_MLLMGeneralizationEvaluation/OriginData_COCO_format",
        "02_PaperData/OriginData_COCO_format",
        "OriginData_COCO_format",
    ]
    probes = ["VisDrone2019-DET-COCO", "UAVDT_COCO", "NWPU_VHR_10_COCO"]
    for drive in ("G:", "E:", "D:", "F:", "C:", "H:"):
        for r in rels:
            p = os.path.join(drive + os.sep, r)
            if any(os.path.isdir(os.path.join(p, x)) for x in probes):
                return p
    # a copied compact index next to the results, so that no flag is needed
    for cand in (os.path.join(REPO, "05_source_context_readout_out", "coco_index"),
                 os.path.join(REPO, "coco_index"),
                 os.path.join(HERE, "coco_index")):
        if any(os.path.isdir(os.path.join(cand, x)) for x in probes):
            return cand
    # last resort: a sibling of the crop-data root
    for base in {os.path.dirname(DATA), DATA}:
        if not base:
            continue
        cand = os.path.join(base, "OriginData_COCO_format")
        if any(os.path.isdir(os.path.join(cand, x)) for x in probes):
            return cand
    return ""


_cfg = _from_config()
DATA = _first_dir([os.environ.get("R17_DATA"), _cfg.get("DATA"), _probe_data()])
CACHE = os.path.dirname(_cfg.get("FEAT_DET") or "") if _cfg.get("FEAT_DET") else ""
FEAT_DET = _first_dir([os.environ.get("R17_FEAT_DET"), _cfg.get("FEAT_DET"),
                       os.path.join(DATA, "00_Result", "cache",
                                    "00_Step1_VFM_detection_extraction_features")])
_feat_cls = _cfg.get("FEAT_CLS") or ""
if _feat_cls and os.path.isdir(_feat_cls + "_repaired"):
    _feat_cls = _feat_cls + "_repaired"
FEAT_CLS = _first_dir([os.environ.get("R17_FEAT_CLS"), _feat_cls,
                       os.path.join(DATA, "00_Result", "cache",
                                    "00_Step1_VFM_classification_extraction_features_repaired")])
COCO = _first_dir([os.environ.get("R17_COCO"), _probe_coco()])

OUT = os.environ.get("R17_OUT") or os.path.join(REPO, "05_source_context_readout_out")
os.makedirs(OUT, exist_ok=True)

PATHS = {"DATA": DATA, "FEAT_DET": FEAT_DET, "FEAT_CLS": FEAT_CLS,
         "COCO": COCO, "OUT": OUT}


def set_coco(path):
    """Override the COCO root at run time (--coco)."""
    global COCO
    if path:
        COCO = os.path.normpath(path)
        PATHS["COCO"] = COCO
    return COCO


def preflight(need=("DATA", "FEAT_DET", "OUT")):
    bad = [k for k in need if not PATHS.get(k)]
    for k, v in PATHS.items():
        flag = ""
        if not v:
            flag = "  <-- required" if k in need else "  <-- optional"
        print("  %-9s %s%s" % (k, v or "<missing>", flag))
    if not PATHS.get("COCO"):
        print("\n  COCO is not set.  r01 then reports only the crop-id overlap, which the\n"
              "  paper withdraws, and cannot decide same-source or same-series overlap.\n"
              "  Point R17_COCO (or --coco) at the folder that contains\n"
              "  VisDrone2019-DET-COCO/annotations/instances_train.json.  r02 needs the\n"
              "  same folder for its source images.")
    if bad:
        print("\nMissing required path(s): %s\nSet R17_%s and rerun."
              % (", ".join(bad), "/R17_".join(bad)))
        return False
    return True


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------- names
_SRC = re.compile(r"^(?P<src>.+)_(?P<obj>\d+)$")


def source_of(fname):
    """'1472_217549.jpg' -> '1472'.  Falls back to the whole stem."""
    stem = os.path.splitext(os.path.basename(fname))[0]
    m = _SRC.match(stem)
    return m.group("src") if m else stem


def series_of(fname):
    """Video / acquisition series of a source image, for UAV-style sets.

    ``0000002_00005_d_0000014.jpg`` -> ``0000002`` (VisDrone video),
    ``M0101_000005.jpg`` -> ``M0101`` (UAVDT sequence).
    """
    stem = os.path.splitext(os.path.basename(fname))[0]
    return stem.split("_")[0]


def coco_name(dataset):
    """Map a crop-folder name onto its COCO-format source folder.

    ``'VisDrone2019-DET-COCO_cropped_objects_224'`` -> ``'VisDrone2019-DET-COCO'``,
    ``'RSOD_cropped_objects_224'`` -> ``'RSOD-COCO'``,
    ``'NWPU_VHR-10_cropped_objects_224'`` -> ``'NWPU_VHR_10_COCO'``.
    Returns '' when no candidate exists, and the caller then reports the
    file-level and series-level keys as unavailable rather than guessing.
    """
    base = dataset.replace("_cropped_objects_224", "")
    cands = [base, base + "_COCO", base + "-COCO",
             base.replace("-", "_"), base.replace("-", "_") + "_COCO",
             base.replace("-", "_") + "-COCO",
             base.replace("_VHR-10", "_VHR_10"), base.replace("_VHR-10", "_VHR_10") + "_COCO",
             base.replace("NWPU_VHR-10", "NWPU_VHR_10") + "_COCO"]
    for cand in cands:
        if cand and os.path.isdir(os.path.join(COCO, cand)):
            return cand
    return ""


def coco_series_map(dataset, split):
    """image_id (as string) -> acquisition series, from the COCO annotation.

    Crop file names keep the COCO image id as ``<id>_<object>.jpg`` but drop the
    original file name, which is where the video or sequence identifier lives.
    This map restores it.  Returns an empty dict when the annotation or the COCO
    root is unavailable, and the caller then falls back to source-level masking.
    """
    return {k: series_of(v) for k, v in coco_image_map(dataset, split).items()}


def coco_image_map(dataset, split):
    """image_id (as string) -> original file stem.

    This is the only sound way to decide whether two crops share a source image.
    The id embedded in a crop file name is re-numbered from zero *inside each
    split*, so the id ``0`` of the training split and the id ``0`` of the
    validation split are different photographs.  Comparing ids across splits
    therefore invents an overlap; comparing the original file stems does not.

    Two layouts are accepted: the full COCO annotation
    ``instances_<split>.json``, and the compact index
    ``instances_<split>_images.json`` produced by ``export_coco_index.py``, which
    keeps only the ``images`` array.  The compact form is what a machine without
    the original detection images needs, because the mapping requires the file
    names and nothing else.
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
        except Exception:                                         # noqa: BLE001
            continue
        return {str(im["id"]): os.path.splitext(os.path.basename(im.get("file_name", "")))[0]
                for im in j.get("images", [])}
    return {}




def scan_split(dataset, split):
    root = os.path.join(DATA, dataset, split)
    if not os.path.isdir(root):
        return {}
    out = {}
    for cls in sorted(d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))):
        out[cls] = sorted(f for f in os.listdir(os.path.join(root, cls))
                          if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))
    return out


def class_dirs(feat_dir):
    if not os.path.isdir(feat_dir):
        return []
    return sorted(d for d in os.listdir(feat_dir)
                  if os.path.isdir(os.path.join(feat_dir, d)))


# ------------------------------------------------- random-ranking baseline
def expected_R_at_k(N, n, k):
    """Exact P(at least one of n relevant items lands in the top k of N)."""
    if N <= 0 or n <= 0:
        return 0.0
    if k >= N:
        return 1.0
    if N - n < k:
        return 1.0
    log_ratio = (math.lgamma(N - n + 1) - math.lgamma(N - n - k + 1)
                 - math.lgamma(N + 1) + math.lgamma(N - k + 1))
    return 1.0 - math.exp(log_ratio)


def expected_AP(N, n):
    """Expected AP of a uniformly random ranking, (n+1)/(N+1).

    Derivation: the expected inverse rank of the i-th relevant item under a
    random permutation is (n+1)/(i(N+1)), so the mean of i/pos_i over i is
    (n+1)/(N+1).  Exact in the limit and accurate to O(1/N) for the sizes here.
    """
    if N <= 0 or n <= 0:
        return 0.0
    return (n + 1.0) / (N + 1.0)


def average_precision(rel_sorted):
    """AP over a relevance vector already ordered by descending score."""
    rel = np.asarray(rel_sorted, dtype=np.float64)
    if rel.size == 0 or rel.sum() == 0:
        return 0.0
    tp = np.cumsum(rel)
    prec = tp / np.arange(1, rel.size + 1)
    return float((prec * rel).sum() / rel.sum())


def first_hit(rel_sorted, k):
    hit = np.flatnonzero(np.asarray(rel_sorted)[:k])
    return bool(hit.size)


# ---------------------------------------------------------------- metrics
def pca_metrics(X):
    """R1, R3, H_var of the correlation matrix of a z-scored feature matrix."""
    X = np.asarray(X, dtype=np.float64)
    sd = X.std(axis=0, ddof=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    C = (Z.T @ Z) / max(Z.shape[0] - 1, 1)
    lam = np.linalg.eigvalsh(C)[::-1]
    lam = np.clip(lam, 1e-12, None)
    tot = lam.sum()
    p = lam / tot
    r1 = float(p[0])
    r3 = float(p[:3].sum()) if p.size >= 3 else 1.0
    hvar = float(-(p * np.log(p)).sum())
    return r1, r3, hvar


def knn_top1(Xtr, ytr, Xte, yte, k=5, T=0.07):
    """Cosine k-NN with temperature-scaled voting, Top-1 in percent."""
    def l2(A):
        return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-12)
    Xtr, Xte = l2(np.asarray(Xtr, np.float32)), l2(np.asarray(Xte, np.float32))
    ytr = np.asarray(ytr)
    S = Xte @ Xtr.T
    k = min(k, S.shape[1])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    rows = np.arange(S.shape[0])[:, None]
    sim = S[rows, idx]
    w = np.exp((sim - sim.max(axis=1, keepdims=True)) / T)
    lab = ytr[idx]
    pred = np.empty(S.shape[0], dtype=object)
    for i in range(S.shape[0]):
        acc = {}
        for c, ww in zip(lab[i], w[i]):
            acc[c] = acc.get(c, 0.0) + ww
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


# ---------------------------------------------------------------- IO
def write_csv(path, rows, keys=None):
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


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)
    log("  wrote %s" % os.path.basename(path))


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_step(fn):
    try:
        return fn() or 0
    except KeyboardInterrupt:
        log("interrupted")
        return 130
    except Exception:                                             # noqa: BLE001
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    print("05_source_context_readout paths")
    ok = preflight()
    raise SystemExit(0 if ok else 2)
