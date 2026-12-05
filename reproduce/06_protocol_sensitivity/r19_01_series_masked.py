#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_01 -- 序列屏蔽检索：正文主表

本脚本把"排除与查询同采集序列的候选"做成主结果，并正面回答审稿人三问：

  Q1 查询集合是否固定？
     -> 两种口径同时出。``paired`` 口径固定查询集合 Q*（屏蔽后仍有同类正样本的
        查询），``all`` 口径保留全部查询、零正样本查询按 0 分计。两者都进 CSV，
        主表用 paired，并把 ``share_query_with_positive`` 一起报出来。

  Q2 机会水平是否按屏蔽后的候选库重算？
     -> 是。每个查询用自己的有效候选库 (N=屏蔽后剩余候选数, r=其中同类数) 重算：
          E[Recall@k] = 1 - C(N-r,k)/C(N,k)
          E[AP]       = ( H_N + (r-1)/(N-1)*(N-H_N) ) / N         <-- 精确式
        注意 r00/r01 用的 ``(r+1)/(N+1)`` 不是随机排序下 AP 的期望，它系统性偏低
        1.5--2.6 倍（r 越稀有偏低越多），把 excess_mAP 抬高。本脚本一律用精确式，
        旧式作为 ``chance_mAP_legacy`` 并列出，方便与 r01 对账。

  Q3 不确定性是否按采集单位估计？
     -> 是。先把查询级指标按采集序列（VisDrone 视频前缀 / UAVDT 序列号）聚合成
        一个数，再对序列做整块百分位 bootstrap，1000 次。切片类数据集（NWPU/RSOD）
        没有序列，单位退化为源影像 id。序列数 < 5 时只报逐序列差值、不出 CI。

另加一个关键对照
----------------
``randdrop``：对每个查询随机剔除与序列屏蔽**相同类别构成**的候选，即对每个类别
从该类候选中随机保留与屏蔽后同数量的样本。重复 ``--rand-draws`` 次取均值。
它回答"候选数量/类别构成变化能解释多少差值"：如果 randdrop 与 series 差不多，
那序列屏蔽的效果只是候选库缩水的副产物；如果 series 明显低于 randdrop，才是
真正的同序列泄漏。

条件定义
--------
  none          提交版协议，不屏蔽
  source        剔除与查询同源影像的候选
  series        剔除与查询同采集序列的候选
                VisDrone / UAVDT：视频或序列前缀
                NWPU-VHR-10 / RSOD：静态切片，无序列，退化为同源影像，并在
                ``series_definition`` 列标 ``source_image_fallback``
                DOTA-v2.0 / TGRS-HRRSD：无 COCO 影像清单，输出 ``series_unavailable``
                行并给出原因，绝不猜

用法
----
    python r19_01_series_masked.py --dry-run
    python r19_01_series_masked.py --quick --device cuda --resume
    python r19_01_series_masked.py --models DINOv3-ViT-Base-lvd1689m \\
        --datasets NWPU_VHR-10_cropped_objects_224 RSOD_cropped_objects_224
    python r19_01_series_masked.py --rand-draws 0 --max-queries-per-class 300

产物（默认 $R19_OUT）
--------------------
    T1_series_main.csv            每数据集一行，模型间算术平均
    T1_series_paired.csv          逐 (model, dataset, scope, condition) 明细
    T1_series_group.csv           九组三条件均值 + 排序变化
    T1_series_paired_summary.csv  模型级 dR1 / dmAP 的 median / IQR
    tab_series_main.tex           booktabs 表
    R19_01_report.md              中文说明

耗时（本机实测，纯 CPU 排序主导；每查询一次 argsort）
----------------------------------------------------
    --quick（每类 300 查询）  约 3--4 分钟 / 模型
    全量（--max-queries-per-class 0）  约 60 分钟 / 模型；DOTA 与 VisDrone 占九成
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import r19_00_common as C

K_LIST = (1, 5, 10)

QUICK_MODELS = [
    "DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-sat493m",
    "RSP-VitAEv2-S", "RSP-RN-50",
    "SelectiveMAE-ViT-Base-4M", "facebook-vit-mae-base", "microsoft-beit-large",
    "timm-eva02-large",
    "google-vit-base", "facebook-convnext-base", "microsoft-swinv2-base",
    "timm-deit3_large",
    "Sentinel2_SwinB_MI_RGB", "Aerial_SwinB_MI",
]
# 单次 argsort 的实测代价（秒/查询），用于运行前给出耗时估计
_SORT_COST = {}
# 特征行数与裁剪文件数不一致的记录。这是**数据完整性**问题，不是脚本问题：
# 若特征缓存在裁剪图被删/被改名之后重新用过，行与文件名就无法一一对应，
# 而屏蔽键又是从文件名推出来的。必须显式落盘，不能只在日志里提一句。
MISMATCH = []


def _sort_cost(N):
    key = int(N)
    if key in _SORT_COST:
        return _SORT_COST[key]
    b = min(64, max(8, N))
    s = np.random.default_rng(0).random((b, N), dtype=np.float32)
    import time
    t = time.time()
    np.argsort(-s, axis=1, kind="mergesort")
    dt = (time.time() - t) / b
    _SORT_COST[key] = dt
    return dt


# ---------------------------------------------------------------- 序列键闸门
_KEY_CACHE = {}


def series_key_ok(dataset):
    """(valid, code)：序列键验收闸，进程内缓存，避免反复扫目录。

    判据（团队裁决）：join_rate >= 0.99；逐标注裁剪数据集再加
    count_match >= 0.95。NWPU 不是逐标注裁剪（count_match 天然约 0.09），
    不拿它否决，故只用 join_rate。DOTA/TGRS 连 images 数组都取不到，
    直接判 key_available=False。
    """
    if dataset not in _KEY_CACHE:
        _, v = C.join_audit(dataset)
        _KEY_CACHE[dataset] = (bool(v["series_key_valid"]), str(v["code"]))
    return _KEY_CACHE[dataset]


# ---------------------------------------------------------------- 读取
def load_side(model, dataset, split, max_per_class=0, seed=20261119, order=None,
              vocab=None, meta_only=False):
    """读一个 split 的特征 + 标签 + 屏蔽键。

    返回 None 表示该 (model,dataset,split) 不完整。
    ``unit`` 是屏蔽/重抽样的键；``unit_kind`` 说明它是什么。
    ``unavailable`` 非空表示屏蔽键不可用（DOTA/TGRS），调用方据此报 n/a。
    ``vocab`` 传入 gallery 侧建立的 类名->序号 表，保证 query 侧用同一套编码；
    查询里出现 gallery 没有的类时报警并丢弃，绝不静默错位。
    ``meta_only=True`` 时只读特征形状（mmap，不载入），用于廉价地重建"单位->查询数"
    映射而不重复矩阵运算。
    """
    feat_dir = os.path.join(C.FEAT_DET, dataset, model, split)
    if not os.path.isdir(feat_dir):
        return None
    scans = C.scan_split(dataset, split, order)
    if not scans:
        return None
    want = C.grouping_unit(dataset)
    img_map = C.coco_image_map(dataset, split)
    ser_map = C.coco_series_map(dataset, split)

    feats, labels, crops, units = [], [], [], []
    classes = []
    rng = np.random.default_rng(seed)
    for fn in sorted(os.listdir(feat_dir)):
        if not fn.endswith(".npy"):
            continue
        cls = fn[:-len("_feat.npy")] if fn.endswith("_feat.npy") else fn[:-4]
        path = os.path.join(feat_dir, fn)
        X = np.load(path, mmap_mode="r") if meta_only else np.load(path)
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        files = scans.get(cls, [])
        n = min(len(files), X.shape[0])
        if len(files) != X.shape[0] and len(files):
            MISMATCH.append({"split": split, "dataset": dataset, "model": model,
                             "class": cls, "n_feature_rows": int(X.shape[0]),
                             "n_crop_files": len(files), "n_used": int(n),
                             "attribution": ("文件多于特征行：末尾文件无特征，忽略" if
                                             len(files) > X.shape[0] else
                                             "特征行多于文件：末尾特征行无法回溯文件名，"
                                             "已丢弃，屏蔽键对这些行不可信")})
            C.log("    note %s/%s/%s: %d 行特征 vs %d 个裁剪文件，取前 %d 行"
                  % (model, dataset, cls, X.shape[0], len(files), n))
        if n == 0:
            continue
        if max_per_class and n > max_per_class:
            pick = np.sort(rng.choice(n, max_per_class, replace=False))
        else:
            pick = np.arange(n)
        if not meta_only:
            feats.append(np.ascontiguousarray(X[pick], dtype=np.float32))
        classes.append(cls)
        # 用**类名字符串**而不是枚举序号做标签：两个 split 的类名集合若不一致
        # （拼写、空格、缺类），序号会错位而名称不会。归类仍是序号（见 cls_id）。
        labels += [cls] * pick.size
        ok = True
        for j in pick:
            f = files[j]
            cid = C.source_of(f)
            crops.append(cid)
            if want == "series_unavailable" or not img_map:
                units.append("")
                ok = False
                continue
            stem = img_map.get(cid, "")
            if not stem:
                units.append("cropid:" + cid)
                ok = False
                continue
            if want == "series":
                units.append(C.series_of(stem))
            else:                                     # source_image
                units.append(stem)
        if not ok and want != "series_unavailable" and img_map:
            C.log("    note %s/%s/%s: 部分裁剪文件名无法在 COCO images 里回溯" %
                  (model, dataset, cls))
    if not labels:
        return None
    if meta_only:
        F = None
    else:
        F = np.vstack(feats)
        F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    unit = np.asarray(units, dtype=object)
    unit_kind = {"series_unavailable": "series_unavailable",
                 "series": "series"}.get(want, "source_image")
    series_def = {"series_unavailable": "unavailable",
                  "series": "acquisition_sequence"}.get(want, "source_image_fallback")
    src = np.asarray([(img_map.get(c, "") or ("cropid:" + c)) for c in crops],
                     dtype=object)
    if vocab is None:
        vocab = {c: i for i, c in enumerate(sorted(set(labels)))}
    keep = np.array([x in vocab for x in labels], dtype=bool)
    if not keep.all():
        C.log("    WARN %s/%s/%s: %d 行属于 gallery 没有的类，已丢弃"
              % (model, dataset, split, int((~keep).sum())))
        F = F[keep]
        y = np.asarray([vocab[labels[i]] for i in np.flatnonzero(keep)],
                       dtype=np.int32)
        unit = unit[keep]
        src = src[keep]
        crops = [c for c, k in zip(crops, keep) if k]
        if F.shape[0] == 0:
            return None
    else:
        y = np.asarray([vocab[x] for x in labels], dtype=np.int32)
    ncls = len(vocab)
    n_rows = int(y.size)
    # avail 必须在丢弃未知类之后再判：全部 unit 都非空**且**通过了 join 验收闸。
    # 只判"非空"是不够的：RSOD 有 22.7% 的裁剪解析不出源影像，那些行会落到
# cropid:<id> 这种唯一键上，于是"没有任何候选被移除"，数值上像"无效应"，
    # 语义上却是"这个键根本没建立起来"。必须显式判 invalid。
    kv_valid, kv_code = series_key_ok(dataset)
    avail = (want != "series_unavailable" and kv_valid and bool(img_map)
             and unit.size > 0 and not any(str(u) == "" for u in unit))
    if not kv_valid:
        unit_kind = kv_code
        avail = False
    return {"F": F, "y": y, "classes": sorted(vocab), "ncls": ncls,
            "unit": unit, "unit_kind": unit_kind, "series_def": series_def,
            "unit_available": avail, "src": src, "cropid": np.asarray(crops),
            "n": (n_rows if meta_only else F.shape[0]),
            "n_unit_missing": int(sum(1 for u in unit if not u)),
            "vocab": vocab, "order": order or C.ORDER}


# ---------------------------------------------------------------- 打分
def _gram(QF, GF, device):
    """块内相似度矩阵。GPU 只加速这里的乘法；排序一律回 CPU 用 numpy 做，
    保证 cuda 与 cpu 两条路径输出**逐位相同**的结果（可复现性优先）。"""
    if device.startswith("cuda"):
        try:
            import torch
            Qt = torch.from_numpy(QF).cuda()
            Gt = torch.from_numpy(GF).cuda()
            with torch.no_grad():
                S = (Qt @ Gt.T).float().cpu().numpy()
            del Qt, Gt
            torch.cuda.empty_cache()
            return S
        except Exception as e:                                    # noqa: BLE001
            C.log("  cuda 不可用（%s），回落到 numpy" % type(e).__name__)
    return QF @ GF.T


def _cond_stats(order, rel, keep):
    """给定**一次排好的全序**与一个 keep 掩码，算出该条件下的逐查询指标。

    order (B,N) 是全库按相似度降序的下标（含被屏蔽项），keep (B,N) 是允许的候选。
    屏蔽只会从序列里删元素，不改变剩余元素的相对次序，所以同一份 order 可以
    服务全部条件与全部随机删减，**不必重排**。这是本脚本能跑完的前提。
    返回的 rank 是"该项在屏蔽后序列里的 1-based 位置"，未被保留处为 0。
    """
    kg = np.take_along_axis(keep, order, axis=1)
    relg = np.take_along_axis(rel, order, axis=1) & kg
    # rank = 该项在**屏蔽后**序列里的 1-based 位置（未保留处为 0）
    rank = np.cumsum(kg, axis=1, dtype=np.int32)
    cum = np.cumsum(relg, axis=1, dtype=np.int32)
    prec = cum / np.maximum(rank, 1)
    ap = (prec * relg).sum(1, dtype=np.float64) / np.maximum(relg.sum(1), 1)
    nrel = relg.sum(1).astype(np.int32)
    ngal = rank[:, -1].copy()
    hits = {}
    for kk in K_LIST:
        # 必须取"屏蔽后前 k 个"的命中，而不是"全序前 k 个"。
        # 被屏蔽项在全序里排在前面时会占住前 k 个位置，直接取 relg[:, :k]
        # 会把 R@k 压成 0（实测过：UAVDT 的 R@1 从 0.46 掉到 0.00）。
        # 正确判据：存在某个位置同时满足 rank<=k（是前 k 个保留项）且 cum>=1（此前有命中）。
        hits[kk] = ((cum >= 1) & (rank <= kk)).any(1).astype(np.float64)
    return ap, hits, nrel, ngal


def _rand_keep(rng, B, N, cls_g, kc, ncls, mode="exact"):
    """按类分层的等量随机删减。

    ``exact``（默认）对每个查询、每个类别 c 精确保留 kc[q,c] 个样本。
    做法：给每个候选抽一个均匀随机键 u，用 ``cls + u/(C+1)`` 做复合键一次排序，
    得到"按类别分组、类内按 u 排序"的次序，类内位置 ``pos`` 就位；
    ``pos < kc`` 恰好等价于"从类 c 的 n_c 个候选里均匀抽 kc 个"。
    当 kc == n_c（该查询没被屏蔽掉任何同类候选）时全部保留，这是必须的：
    否则"随机删减"会在本不该删的情况下删东西，把 randdrop 压低成假阳性。

    ``rate`` 只按 p = kc/n_c 独立伯努利保留，不排序，零开销，但保留数量是随机的。
    """
    if mode == "rate":
        p = np.zeros((B, N), dtype=np.float64)
        cnt = np.bincount(cls_g, minlength=ncls).astype(np.float64)
        cnt[cnt == 0] = 1.0
        pr = kc / cnt[None, :]
        p = pr[np.arange(B)[:, None], cls_g[None, :]]
        return rng.random((B, N)) < p

    u = rng.random((B, N))
    comp = cls_g[None, :].astype(np.float64) + u / (ncls + 1.0)
    o2 = np.argsort(comp, axis=1, kind="quicksort")
    cls_seq = cls_g[o2]
    ar = np.arange(N, dtype=np.int64)[None, :]
    newc = np.ones((B, N), dtype=bool)
    newc[:, 1:] = cls_seq[:, 1:] != cls_seq[:, :-1]
    start = np.maximum.accumulate(np.where(newc, ar, 0), axis=1)
    pos = ar - start
    thr = kc[np.arange(B)[:, None], cls_seq]
    kept = pos < thr
    keep = np.empty((B, N), dtype=bool)
    np.put_along_axis(keep, o2, kept, axis=1)
    return keep


def score_cell(G, Q, rand_draws=5, seed=20261119, block=64, device="cpu",
               rand_mode="exact"):
    """一个 (model, dataset) 的逐查询指标。返回字典的数组。"""
    yg, yq = G["y"], Q["y"]
    nq = Q["n"]
    n_gal = G["n"]
    conds = ["none"]
    if G["unit_available"] and Q["unit_available"]:
        conds.append("series")
    src_ok = bool(G["src"].size) and not any(
        str(s).startswith("cropid:") for s in G["src"])
    if src_ok:
        conds.append("source")

    out = {"n_query": nq, "n_gallery": n_gal, "conds": conds,
           "ap": {c: np.zeros(nq) for c in conds},
           "r1": {c: np.zeros(nq) for c in conds},
           "r5": {c: np.zeros(nq) for c in conds},
           "nrel": {c: np.zeros(nq, dtype=np.int32) for c in conds},
           "ngal": {c: np.zeros(nq, dtype=np.int32) for c in conds},
           "ap_rd": np.zeros(nq), "r1_rd": np.zeros(nq),
           "ap_rd_ok": np.zeros(nq, dtype=np.int32)}
    rng = np.random.default_rng(seed)
    ncls = G["ncls"]
    if G["classes"] != Q["classes"]:
        C.log("    WARN %s/%s: 两个 split 的类名集合不同，只有交集类会被算成同类；"
              "train=%d val=%d" % (model, dataset, len(G["classes"]), len(Q["classes"])))

    for i0 in range(0, nq, block):
        i1 = min(i0 + block, nq)
        QF = Q["F"][i0:i1]
        S = _gram(QF, G["F"], device)
        order = np.argsort(-S, axis=1, kind="mergesort")
        rel = (yq[i0:i1, None] == yg[None, :])
        B = i1 - i0
        ones = np.ones_like(rel)

        # none
        ap, hits, nrel, ngal = _cond_stats(order, rel, ones)
        out["ap"]["none"][i0:i1] = ap
        out["r1"]["none"][i0:i1] = hits[1]
        out["r5"]["none"][i0:i1] = hits[5]
        out["nrel"]["none"][i0:i1] = nrel
        out["ngal"]["none"][i0:i1] = ngal

        if "series" in conds:
            keep = Q["unit"][i0:i1, None] != G["unit"][None, :]
            ap, hits, nrel, ngal = _cond_stats(order, rel, keep)
            out["ap"]["series"][i0:i1] = ap
            out["r1"]["series"][i0:i1] = hits[1]
            out["r5"]["series"][i0:i1] = hits[5]
            out["nrel"]["series"][i0:i1] = nrel
            out["ngal"]["series"][i0:i1] = ngal

            if rand_draws > 0:
                # 屏蔽后每类剩余数 -> (B, C)
                kc = np.zeros((B, ncls), dtype=np.int32)
                kept_y = np.where(keep, yg[None, :], -1)
                for ci in range(ncls):
                    kc[:, ci] = (kept_y == ci).sum(1)
                acc_ap = np.zeros(B); acc_r1 = np.zeros(B)
                for _ in range(rand_draws):
                    kr = _rand_keep(rng, B, n_gal, yg, kc, ncls, rand_mode)
                    a2, h2, _, _ = _cond_stats(order, rel, kr)
                    acc_ap += a2; acc_r1 += h2[1]
                out["ap_rd"][i0:i1] = acc_ap / rand_draws
                out["r1_rd"][i0:i1] = acc_r1 / rand_draws
                out["ap_rd_ok"][i0:i1] = 1

        if "source" in conds:
            keep = Q["src"][i0:i1, None] != G["src"][None, :]
            ap, hits, nrel, ngal = _cond_stats(order, rel, keep)
            out["ap"]["source"][i0:i1] = ap
            out["r1"]["source"][i0:i1] = hits[1]
            out["r5"]["source"][i0:i1] = hits[5]
            out["nrel"]["source"][i0:i1] = nrel
            out["ngal"]["source"][i0:i1] = ngal
    return out


# ---------------------------------------------------------------- 汇总
def _cell_rows(model, dataset, res, G, Q, seed):
    """把逐查询数组折成 CSV 行（scope = paired / all）。"""
    g = C.GROUP.get(model, "?")
    rows = []
    if "series" not in res["conds"]:
        rows.append({
            "dataset": dataset, "model": model, "group": g,
            "scope": "n/a", "condition": "series_unavailable",
            "series_definition": "unavailable", "grouping_unit": C.grouping_unit(dataset),
            "n_query": res["n_query"], "n_query_used": "n/a",
            "n_query_no_positive": "n/a", "share_query_no_positive": "n/a",
            "n_gallery": res["n_gallery"],
            "R1": "n/a", "R5": "n/a", "mAP": "n/a",
            "chance_R1": "n/a", "chance_mAP": "n/a", "chance_mAP_legacy": "n/a",
            "excess_mAP": "n/a", "R1_randdrop": "n/a", "mAP_randdrop": "n/a",
            "paired_dR1": "n/a", "paired_dmAP": "n/a",
            "reason": C.NO_IMAGE_MAP.get(dataset, "屏蔽键不可用"),
        })
        return rows

    ser = res["nrel"]["series"] > 0
    n_no_pos = int((~ser).sum())
    for scope in ("paired", "all"):
        if scope == "paired":
            sel = ser
            if sel.sum() == 0:
                continue
        else:
            sel = np.ones(res["n_query"], dtype=bool)
        d = {}
        for i, c in enumerate(res["conds"]):
            if c == "series" and scope == "paired":
                pass
            s = sel
            nrel = res["nrel"][c][s]
            ngal = res["ngal"][c][s]
            ap = res["ap"][c][s]
            r1 = res["r1"][c][s]
            r5 = res["r5"][c][s]
            ch_ap = np.array([C.expected_AP(int(N), int(r))
                              for N, r in zip(ngal, nrel)], dtype=np.float64)
            ch_r1 = np.where(ngal > 0, nrel / np.maximum(ngal, 1), 0.0)
            ch_ap_old = np.array([C.expected_AP_legacy(int(N), int(r))
                                  for N, r in zip(ngal, nrel)], dtype=np.float64)
            d[c] = {
                "n": int(s.sum()),
                "R1": float(r1.mean()) if r1.size else float("nan"),
                "R5": float(r5.mean()) if r5.size else float("nan"),
                "mAP": float(ap.mean()) if ap.size else float("nan"),
                "chance_R1": float(ch_r1.mean()) if ch_r1.size else float("nan"),
                "chance_mAP": float(ch_ap.mean()) if ch_ap.size else float("nan"),
                "chance_mAP_legacy": float(ch_ap_old.mean()) if ch_ap_old.size else float("nan"),
                "nrel": nrel, "ngal": ngal, "ap": ap, "r1": r1,
                "units": Q["unit"][s],
            }
        for c in res["conds"]:
            v = d[c]
            row = {
                "dataset": dataset, "model": model, "group": g,
                "scope": scope, "condition": c,
                "series_definition": Q["series_def"],
                "grouping_unit": Q["unit_kind"],
                "n_query": res["n_query"], "n_query_used": v["n"],
                "n_query_no_positive": n_no_pos if scope == "paired" else
                int((res["nrel"]["none"] == 0).sum()),
                "share_query_no_positive": (n_no_pos / max(res["n_query"], 1)
                                            if scope == "paired" else
                                            float((res["nrel"]["none"] == 0).sum())
                                            / max(res["n_query"], 1)),
                "n_gallery": res["n_gallery"],
                "n_gallery_after": float(v["ngal"].mean()) if v["ngal"].size else float("nan"),
                "R1": v["R1"], "R5": v["R5"], "mAP": v["mAP"],
                "chance_R1": v["chance_R1"], "chance_mAP": v["chance_mAP"],
                "chance_mAP_legacy": v["chance_mAP_legacy"],
                "excess_mAP": v["mAP"] - v["chance_mAP"],
                "R1_randdrop": "n/a", "mAP_randdrop": "n/a",
                "paired_dR1": "n/a", "paired_dmAP": "n/a", "reason": "",
            }
            if scope == "paired" and c == "series":
                row["R1_randdrop"] = (float(res["r1_rd"][sel].mean())
                                      if res["ap_rd_ok"][sel].any() else "n/a")
                row["mAP_randdrop"] = (float(res["ap_rd"][sel].mean())
                                       if res["ap_rd_ok"][sel].any() else "n/a")
            rows.append(row)
        # 配对差只写在 series 那三行
        if "series" in res["conds"]:
            dR1 = d["series"]["R1"] - d["none"]["R1"]
            dmAP = d["series"]["mAP"] - d["none"]["mAP"]
            for row in rows:
                if (row["model"] == model and row["dataset"] == dataset
                        and row["scope"] == scope and row["condition"] == "series"):
                    row["paired_dR1"] = dR1
                    row["paired_dmAP"] = dmAP
                    row["_dR1"] = dR1
                    row["_dmAP"] = dmAP
    return rows


def _unit_delta(res, sel, unit_key, tgt="series"):
    """按重抽样单位聚合的配对差，供整块 bootstrap 用。"""
    none_ap = res["ap"]["none"][sel]
    none_r1 = res["r1"]["none"][sel]
    if tgt not in res["ap"]:
        return np.array([]), np.array([]), np.array([])
    t_ap = res["ap"][tgt][sel]
    t_r1 = res["r1"][tgt][sel]
    u = np.asarray([str(x) for x in unit_key[sel]])
    if u.size == 0:
        return np.array([]), np.array([]), np.array([])
    keys, inv = np.unique(u, return_inverse=True)
    d_ap = np.zeros(keys.size); d_r1 = np.zeros(keys.size)
    cnt = np.zeros(keys.size)
    np.add.at(d_ap, inv, t_ap - none_ap)
    np.add.at(d_r1, inv, t_r1 - none_r1)
    np.add.at(cnt, inv, 1.0)
    m = cnt > 0
    return d_r1[m] / cnt[m], d_ap[m] / cnt[m], keys[m]


def make_main_table(paired_rows, datasets, seed, n_boot=1000,
                    maxq=0, order=None):
    """每数据集一行，模型间算术平均。CI 用单位级整块 bootstrap。"""
    main = []
    for ds in datasets:
        sub = [r for r in paired_rows if r["dataset"] == ds]
        avail = [r for r in sub if r["scope"] == "paired" and r["condition"] == "series"
                 and isinstance(r["mAP"], float)]
        unit = C.grouping_unit(ds)
        rec = {"dataset": ds, "n_models": len(avail), "grouping_unit": unit}
        if not avail:
            rec.update({
                "n_gallery_before": (sub[0]["n_gallery"] if sub else "n/a"),
                "n_gallery_after": "n/a",
                "share_query_with_positive": "n/a",
                "R1_before": "n/a", "R1_after": "n/a", "dR1": "n/a",
                "R1_chance_before": "n/a", "R1_chance_after": "n/a",
                "mAP_before": "n/a", "mAP_after": "n/a", "dmAP": "n/a",
                "chance_mAP_before": "n/a", "chance_mAP_after": "n/a",
                "excess_mAP_before": "n/a", "excess_mAP_after": "n/a",
                "R1_randdrop": "n/a", "mAP_randdrop": "n/a",
                "dR1_ci_lo": "n/a", "dR1_ci_hi": "n/a",
                "dmAP_ci_lo": "n/a", "dmAP_ci_hi": "n/a",
                "n_resample_units": "n/a", "dR1_unitweighted": "n/a",
                "dmAP_unitweighted": "n/a", "note": "series 不可用",
            })
            main.append(rec)
            continue

        def _m(key):
            vals = [r[key] for r in avail if isinstance(r.get(key), float)]
            return float(np.mean(vals)) if vals else float("nan")

        none_rows = [r for r in sub if r["scope"] == "paired"
                     and r["condition"] == "none" and isinstance(r["mAP"], float)]

        def _mn(key):
            vals = [r[key] for r in none_rows if isinstance(r.get(key), float)]
            return float(np.mean(vals)) if vals else float("nan")

        rec.update({
            "n_gallery_before": avail[0]["n_gallery"],
            "n_gallery_after": _m("n_gallery_after"),
            "share_query_with_positive": float(np.mean(
                [1.0 - r["share_query_no_positive"] for r in avail])),
            "R1_before": _mn("R1"), "R1_after": _m("R1"),
            "dR1": _m("R1") - _mn("R1"),
            "R1_chance_before": _mn("chance_R1"),
            "R1_chance_after": _m("chance_R1"),
            "mAP_before": _mn("mAP"), "mAP_after": _m("mAP"),
            "dmAP": _m("mAP") - _mn("mAP"),
            "chance_mAP_before": _mn("chance_mAP"),
            "chance_mAP_after": _m("chance_mAP"),
            "excess_mAP_before": _mn("excess_mAP"),
            "excess_mAP_after": _m("excess_mAP"),
            "R1_randdrop": _m("R1_randdrop"),
            "mAP_randdrop": _m("mAP_randdrop"),
            "note": "",
        })

        # 单位级整块 bootstrap：先把 model x query 的配对差按单位平均，
        # 再对单位重抽。模型是固定的，不重抽。
        cache = os.path.join(C.OUT, "cells", "T1_%s.npz" % _safe(ds))
        ensure_nq(ds, seed, maxq, order)
        dR1_u, dmAP_u, nunits = np.array([]), np.array([]), 0
        z = None
        cache_keys = set()
        if os.path.isfile(cache):
            try:
                z = np.load(cache, allow_pickle=True)
                cache_keys = set(z.files)
                w = z["nunits"]
                if z["keys"].size:
                    dR1_u = z["dR1"] / np.maximum(w, 1)
                    dmAP_u = z["dmAP"] / np.maximum(w, 1)
                nunits = int(z["keys"].size)
            except Exception:                                     # noqa: BLE001
                z = None
        if nunits < 5 or dR1_u.size < 5:
            rec["dR1_unitweighted"] = "n/a"
            rec["dmAP_unitweighted"] = "n/a"
        if nunits >= 5 and dR1_u.size >= 5:
            # CI 的统计量必须是**查询等权**：重抽样单位是采集序列，但在每次重抽
            # 内部仍按查询平均（单位内查询数作权重）。这样点估计与区间同量，
            # 否则会出现"点估计落在区间外"的假象（单位等权 vs 查询等权差 0.15）。
            nq = np.asarray(z["nq"], dtype=np.float64) if "nq" in cache_keys else None
            lo, hi, mu = _wboot(dR1_u, nq, n_boot, seed)
            rec["dR1_ci_lo"], rec["dR1_ci_hi"] = lo, hi
            lo2, hi2, mu2 = _wboot(dmAP_u, nq, n_boot, seed)
            rec["dmAP_ci_lo"], rec["dmAP_ci_hi"] = lo2, hi2
            rec["n_resample_units"] = nunits
            # 单位等权的点估计：每个采集序列一票。留作对照，写进报告。
            rec["dR1_unitweighted"] = float(np.mean(dR1_u))
            rec["dmAP_unitweighted"] = float(np.mean(dmAP_u))
            rec["_qw_dR1"] = float(mu)
            rec["_qw_dmAP"] = float(mu2)
        else:
            rec["dR1_ci_lo"] = rec["dR1_ci_hi"] = "n/a"
            rec["dmAP_ci_lo"] = rec["dmAP_ci_hi"] = "n/a"
            rec["n_resample_units"] = nunits
            rec["note"] = ("重抽样单位 %d < 5，不出 CI" % nunits)
        main.append(rec)
    return main


def unit_query_counts(dataset, seed=20261119, maxq=0, order=None):
    """单位 -> 查询数。只读特征形状（mmap），不做任何矩阵运算。

    查询子样本由 (seed, maxq, order) 唯一确定，且与模型无关，所以取任一个有
    特征目录的模型即可复现同一批查询。
    """
    root = os.path.join(C.FEAT_DET, dataset)
    if not os.path.isdir(root):
        return {}
    for model in sorted(os.listdir(root)):
        if not os.path.isdir(os.path.join(root, model, "val_data")):
            continue
        Q = load_side(model, dataset, "val_data", maxq, seed, order, meta_only=True)
        if Q is None:
            continue
        from collections import Counter
        return dict(Counter(str(x) for x in Q["unit"]))
    return {}


def ensure_nq(dataset, seed=20261119, maxq=0, order=None):
    """给已有的 cells/*.npz 补上 nq（单位查询数），幂等。"""
    path = os.path.join(C.OUT, "cells", "T1_%s.npz" % _safe(dataset))
    if not os.path.isfile(path):
        return None
    z = np.load(path, allow_pickle=True)
    if "nq" in z.files:
        return z
    cnt = unit_query_counts(dataset, seed, maxq, order)
    keys = [str(x) for x in z["keys"]]
    nq = np.array([cnt.get(k, 0) for k in keys], dtype=np.float64)
    np.savez(path, keys=z["keys"], dR1=z["dR1"], dmAP=z["dmAP"],
             nunits=z["nunits"], nq=nq)
    C.log("  cells/%s: 补 nq（%d 个单位，共 %d 条查询）"
          % (os.path.basename(path), nq.size, int(nq.sum())))
    return np.load(path, allow_pickle=True)


def _wboot(per_unit, weight, n_boot=1000, seed=20261119, alpha=0.05):
    """按单位重抽、但重抽内部按查询数加权的百分位 bootstrap。

    ``per_unit`` 是每个采集单位上的**查询平均**配对差（模型已平均），
    ``weight`` 是该单位的查询数。统计量 = Σ(w_i·d_i)/Σw_i，
    恰好等于"重抽样采集序列、内部仍按查询平均"的查询等权配对差。
    这样点估计（查询等权）与区间同量。
    """
    d = np.asarray(per_unit, dtype=np.float64)
    if weight is None:
        w = np.ones_like(d)
    else:
        w = np.asarray(weight, dtype=np.float64)
        if w.size != d.size:
            w = np.ones_like(d)
    ok = np.isfinite(d) & np.isfinite(w) & (w > 0)
    d, w = d[ok], w[ok]
    if d.size < 5:
        return float("nan"), float("nan"), float("nan")
    point = float((w * d).sum() / w.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    ww = w[idx]; dd = d[idx]
    boots = (ww * dd).sum(1) / ww.sum(1)
    return (float(np.percentile(boots, 100 * alpha / 2)),
            float(np.percentile(boots, 100 * (1 - alpha / 2))), point)


def _safe(s):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s))


def group_table(paired_rows):
    """九组在三条件下的均值，以及排序是否变化。"""
    out = []
    for g in C.GROUP_ORDER:
        rec = {"group": g}
        got = False
        for c in ("none", "source", "series"):
            sub = [r for r in paired_rows if r.get("group") == g
                   and r.get("condition") == c and r.get("scope") == "paired"
                   and isinstance(r.get("mAP"), float)]
            if not sub:
                rec["n_%s" % c] = 0
                rec["R1_%s" % c] = "n/a"; rec["mAP_%s" % c] = "n/a"
                rec["excess_mAP_%s" % c] = "n/a"
                continue
            got = True
            rec["n_%s" % c] = len(sub)
            rec["R1_%s" % c] = float(np.mean([r["R1"] for r in sub]))
            rec["mAP_%s" % c] = float(np.mean([r["mAP"] for r in sub]))
            rec["excess_mAP_%s" % c] = float(np.mean([r["excess_mAP"] for r in sub]))
        if got:
            out.append(rec)

    # 排序：按 mAP_after 与 mAP_before 各自排序，比较
    def _order(key):
        vals = [(r["group"], r.get(key)) for r in out
                if isinstance(r.get(key), float)]
        return [x for x, _ in sorted(vals, key=lambda t: (-t[1], t[0]))]

    o_before, o_after = _order("mAP_none"), _order("mAP_series")
    if not o_after:
        o_after = _order("mAP_source")
    inv = []
    for i in range(len(o_before)):
        for j in range(i + 1, len(o_before)):
            a, b = o_before[i], o_before[j]
            if a in o_after and b in o_after and o_after.index(a) > o_after.index(b):
                inv.append("%s/%s" % (a, b))
    meta = {"same_order": o_before == o_after, "n_inversions": len(inv),
            "swapped": ";".join(inv) if inv else "-",
            "order_before": " > ".join(o_before),
            "order_after": " > ".join(o_after)}
    return out, meta


def reconcile_unavailable(rows):
    """把 NO_IMAGE_MAP 里的数据集统一成 series_unavailable 口径。

    必须做这一步的原因：屏蔽键的可信度是**数据属性**，不是某次跑法的属性。
    如果某个数据集的裁剪文件名只有一部分能回溯到源影像（RSOD 的验证集就是这样），
    那次跑出来的 "series" 数字其实是"只对可回溯那部分做屏蔽"的结果，
    把它和 series_unavailable 并列会让人以为"该数据集没有泄漏"，这是过度解读。
    所以：删掉这些数据集的 source/series 行，补一条 series_unavailable 行，
    `none` 行保留（论文只报未屏蔽分数）。
    """
    bad = set(C.NO_IMAGE_MAP)
    keep, seen = [], set()
    for r in rows:
        ds = r.get("dataset")
        if ds in bad:
            if r.get("condition") in ("series", "source"):
                continue
            if r.get("condition") == "series_unavailable":
                keep.append(r); seen.add(ds)
            else:
                keep.append(r)
        else:
            keep.append(r)
    for ds in bad:
        if ds in seen:
            continue
        base = [r for r in rows if r.get("dataset") == ds
                and r.get("condition") == "none" and r.get("scope") == "paired"]
        if not base:
            continue
        b = dict(base[0])
        b.update({"scope": "n/a", "condition": "series_unavailable",
                  "series_definition": "unavailable",
                  "grouping_unit": "series_unavailable",
                  "n_query_used": "n/a", "n_query_no_positive": "n/a",
                  "share_query_no_positive": "n/a", "n_gallery_after": "n/a",
                  "R1": "n/a", "R5": "n/a", "mAP": "n/a", "chance_R1": "n/a",
                  "chance_mAP": "n/a", "chance_mAP_legacy": "n/a",
                  "excess_mAP": "n/a", "R1_randdrop": "n/a",
                  "mAP_randdrop": "n/a", "paired_dR1": "n/a", "paired_dmAP": "n/a",
                  "reason": C.NO_IMAGE_MAP.get(ds, "屏蔽键不可信")})
        for k in ("_dR1", "_dmAP"):
            b.pop(k, None)
        keep.append(b)
        seen.add(ds)
    return keep


def _dr1(r):
    v = r.get("_dR1", r.get("paired_dR1"))
    try:
        return float(v)
    except Exception:                                             # noqa: BLE001
        return float("nan")


def _dmap(r):
    v = r.get("_dmAP", r.get("paired_dmAP"))
    try:
        return float(v)
    except Exception:                                             # noqa: BLE001
        return float("nan")


def paired_summary(paired_rows):
    """模型级配对差 dR1 / dmAP 的 median / IQR。"""
    out = []
    for ds in sorted({r["dataset"] for r in paired_rows}):
        # _dR1 只在本次进程内存在；从 CSV 恢复（--resume 的多段跑法）时
        # 必须回落到已落盘的 paired_dR1 列，否则 resume 之后分布表会全变 n/a。
        sub = [r for r in paired_rows if r["dataset"] == ds and r["scope"] == "paired"
               and r["condition"] == "series"
               and isinstance(_dr1(r), float)]
        if not sub:
            out.append({"dataset": ds, "n_models": 0, "dR1_median": "n/a",
                        "dR1_q1": "n/a", "dR1_q3": "n/a", "dR1_iqr": "n/a",
                        "dmAP_median": "n/a", "dmAP_q1": "n/a", "dmAP_q3": "n/a",
                        "dmAP_iqr": "n/a", "n_negative_dR1": "n/a"})
            continue
        a = np.array([_dr1(r) for r in sub])
        b = np.array([_dmap(r) for r in sub])
        out.append({
            "dataset": ds, "n_models": len(sub),
            "dR1_median": float(np.median(a)),
            "dR1_q1": float(np.percentile(a, 25)),
            "dR1_q3": float(np.percentile(a, 75)),
            "dR1_iqr": float(np.percentile(a, 75) - np.percentile(a, 25)),
            "dmAP_median": float(np.median(b)),
            "dmAP_q1": float(np.percentile(b, 25)),
            "dmAP_q3": float(np.percentile(b, 75)),
            "dmAP_iqr": float(np.percentile(b, 75) - np.percentile(b, 25)),
            "n_negative_dR1": int((a < 0).sum()),
        })
    return out


# ---------------------------------------------------------------- 主流程
def _write_cache(dataset, model, res, Q, G):
    """把逐查询结果追加进 $OUT/cells/T1_<dataset>.npz 的单位累加器。

    只用 (单位, 配对差) 的累加和，避免把逐查询数组存盘后难以合并。
    series 条件与 none 在 Q* 上配对；单位级差值先求和、再在汇总时除以计数。
    """
    d = os.path.join(C.OUT, "cells")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "T1_%s.npz" % _safe(dataset))
    if "series" not in res["conds"]:
        return
    sel = res["nrel"]["series"] > 0
    dR1, dmAP, keys = _unit_delta(res, sel, Q["unit"])
    if keys.size == 0:
        return
    if os.path.isfile(path):
        try:
            z = np.load(path, allow_pickle=True)
            okeys = [str(x) for x in z["keys"]]
            odR1, odmAP, ow = z["dR1"].copy(), z["dmAP"].copy(), z["nunits"].copy()
        except Exception:                                         # noqa: BLE001
            okeys, odR1, odmAP, ow = [], np.array([]), np.array([]), np.array([])
    else:
        okeys, odR1, odmAP, ow = [], np.array([]), np.array([]), np.array([])
    allk = list(okeys) + [str(k) for k in keys]
    uk, inv = np.unique(allk, return_inverse=True)
    idx_old = inv[:len(okeys)]
    idx_new = inv[len(okeys):]
    dR1_s = np.zeros(uk.size); dmAP_s = np.zeros(uk.size); w = np.zeros(uk.size)
    np.add.at(dR1_s, idx_old, odR1); np.add.at(dmAP_s, idx_old, odmAP)
    np.add.at(w, idx_old, ow)
    np.add.at(dR1_s, idx_new, dR1); np.add.at(dmAP_s, idx_new, dmAP)
    np.add.at(w, idx_new, 1.0)
    # 每个单位里的**查询数**。CI 的统计量要按查询等权平均，只存单位均值不够：
    # 单位内查询数不等时，按单位等权会给出另一个估计量（UAVDT 上差 0.15）。
    uq = np.zeros(uk.size)
    for j, k in enumerate(allk):
        pass
    from collections import Counter as _Ctr
    cnt = _Ctr(str(x) for x in Q["unit"])
    for i, k in enumerate(uk):
        uq[i] = cnt.get(str(k), 0)
    np.savez(path, keys=uk, dR1=dR1_s, dmAP=dmAP_s, nunits=w, nq=uq)


def build_model_list(args):
    if args.models:
        return list(args.models)
    if args.quick:
        return list(QUICK_MODELS)
    return [m for m in C.GROUP if m not in C.DEFECTIVE]


def main():
    ap = argparse.ArgumentParser(
        description="序列屏蔽检索：三条件 + 配对口径 + 机会水平重算 + 单位级 bootstrap")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--max-queries-per-class", type=int, default=0,
                    help="每类最多取多少查询，0 = 全量（DOTA/VisDrone 全量很慢）")
    ap.add_argument("--rand-draws", type=int, default=5,
                    help="等量随机删减的重复次数，0 = 跳过")
    ap.add_argument("--randdrop-mode", default="exact", choices=("exact", "rate"),
                    help="exact = 逐类精确保留同数量（需每抽一次多排一次序，慢）；"
                         "rate = 按比例独立保留（零开销，但保留数量随机）")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cpu", help="cpu 或 cuda")
    ap.add_argument("--block", type=int, default=64)
    # 默认种子取 20261117：论文表 10 的 0.851 / 0.397 / -0.4544 与 46 个重抽样单元
    # 就是在这个种子下的类别平衡子样本上得到的。改这个默认值会让下文所有数字
    # 与论文不再逐位一致，请勿随手机动。
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--order", default="listdir", choices=("listdir", "sorted"))
    ap.add_argument("--quick", action="store_true",
                    help="14 个代表模型 + 每类 300 查询（与 r01 的既有跑法对齐）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="只从现有的 T1_series_paired.csv 重建主表/分组表/分布表/"
                         "tex/报告，不算任何检索。用于把多段跑法（例如先跑五个数据集、"
                         "再单独跑 VisDrone）合并成一张表。")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--coco", default=None)
    ap.add_argument("--allow-no-coco", action="store_true",
                    help="COCO 缺失时仍继续（只能产出 none 条件，"
                         "series 全部报 series_unavailable）")
    args = ap.parse_args()

    C.set_out(args.out)
    if args.coco:
        C.set_coco(args.coco)
    C.set_order(args.order)
    C.log("r19_01 start  (seed=%d, order=%s, device=%s)"
          % (args.seed, args.order, args.device))
    if not C.preflight(("DATA", "FEAT_DET", "OUT")):
        return 2
    if not C.COCO and not args.allow_no_coco and not args.dry_run:
        C.log("COCO 未定位 -> series/source 屏蔽会全部变成 series_unavailable，")
        C.log("  UAVDT 的序列屏蔽这一主结果将无法复现。先运行：")
        C.log("    python r19_00_common.py --scan")
        C.log("  再把打印出的候选目录设为 R19_COCO，或用 --coco <dir>。")
        C.log("  确实只想算 none 条件（例如先验证流程），加 --allow-no-coco。")
        return 2

    # 序列键验收闸：先把六个数据集的 join 审计落盘，再决定谁进 series 条件
    audit_rows, audit_verdict = [], []
    for ds in C.DET_DATASETS:
        rows_, v_ = C.join_audit(ds)
        audit_rows += rows_
        audit_verdict.append({"dataset": ds, "series_key_valid": v_["series_key_valid"],
                              "code": v_["code"],
                              "key_available": v_["key_available"]})
        C.log("  join 闸门 %-45s valid=%-5s code=%s"
              % (ds.replace("_cropped_objects_224", ""), v_["series_key_valid"],
                 v_["code"]))
    C.write_csv(os.path.join(C.OUT, "T1_series_join_audit.csv"), audit_rows,
                ["dataset", "split", "n_crops", "n_ids", "join_rate",
                 "n_src_with_annotations", "count_match", "key_available",
                 "series_key_valid", "note"])

    models = build_model_list(args)
    datasets = args.datasets or C.DET_DATASETS
    maxq = args.max_queries_per_class or (300 if args.quick else 0)

    if args.dry_run:
        C.log("dry-run：只报规模与耗时估计")
        tot = 0.0
        for ds in datasets:
            G = C.scan_split(ds, "train_data", args.order)
            Qn = sum(len(v) for v in C.scan_split(ds, "val_data", args.order).values())
            ng = sum(len(v) for v in G.values())
            ug = C.grouping_unit(ds)
            nq_eff = 0
            if maxq:
                key = os.path.join(C.FEAT_DET, ds, models[0], "val_data")
                per = []
                if os.path.isdir(key):
                    for fn in sorted(os.listdir(key)):
                        if fn.endswith("_feat.npy"):
                            per.append(min(np.load(os.path.join(key, fn)).shape[0], maxq))
                nq_eff = int(sum(per)) if per else min(Qn, maxq * max(len(G), 1))
            else:
                nq_eff = Qn
            cost = nq_eff * _sort_cost(max(ng, 8)) if ng else 0.0
            tot += cost
            C.log("  %-45s unit=%-20s gallery=%7d queries=%7d -> 排序估时 %6.1f s"
                  % (ds, ug, ng, nq_eff, cost))
        C.log("  单模型合计约 %.1f 分钟；%d 个模型约 %.1f 小时"
              % (tot / 60.0, len(models), tot * len(models) / 3600.0))
        C.log("  （随机删减复用同一次 argsort，不额外增加排序开销）")
        C.log("dry-run 完成，未计算任何指标")
        return 0

    if args.report_only:
        rows_all = C.read_csv_num(os.path.join(C.OUT, "T1_series_paired.csv"))
        if not rows_all:
            C.log("  T1_series_paired.csv 不存在或为空，先跑正式流程")
            return 2
        n0 = len(rows_all)
        rows_all = reconcile_unavailable(rows_all)
        C.log("  report-only：读入 %d 行明细，口径统一后 %d 行（%d 行因屏蔽键不可信被移除）"
              % (n0, len(rows_all), n0 - len(rows_all)))
        C.write_csv(os.path.join(C.OUT, "T1_series_paired.csv"), rows_all,
                    ["dataset", "model", "group", "scope", "condition",
                     "series_definition", "grouping_unit", "n_query",
                     "n_query_used", "n_query_no_positive",
                     "share_query_no_positive", "n_gallery", "n_gallery_after",
                     "R1", "R5", "mAP", "chance_R1", "chance_mAP",
                     "chance_mAP_legacy", "excess_mAP", "R1_randdrop",
                     "mAP_randdrop", "paired_dR1", "paired_dmAP", "reason"])
        main_rows = make_main_table(rows_all, datasets, args.seed, args.n_boot,
                                    maxq, args.order)
        mk = ["dataset", "n_models", "grouping_unit", "n_gallery_before",
              "n_gallery_after", "share_query_with_positive", "R1_before",
              "R1_after", "dR1", "R1_chance_before", "R1_chance_after", "mAP_before",
              "mAP_after", "dmAP", "chance_mAP_before", "chance_mAP_after",
              "excess_mAP_before", "excess_mAP_after", "R1_randdrop", "mAP_randdrop",
              "dR1_ci_lo", "dR1_ci_hi", "dmAP_ci_lo", "dmAP_ci_hi",
              "n_resample_units", "dR1_unitweighted", "dmAP_unitweighted"]
        C.write_csv(os.path.join(C.OUT, "T1_series_main.csv"), main_rows, mk)
        gs, meta = group_table(rows_all)
        C.write_csv(os.path.join(C.OUT, "T1_series_group.csv"), gs)
        ps = paired_summary(rows_all)
        C.write_csv(os.path.join(C.OUT, "T1_series_paired_summary.csv"), ps)
        _write_tex(main_rows)
        _write_report(args, models, datasets, main_rows, gs, meta, ps, rows_all, maxq)
        C.log("report-only 完成 -> %s" % C.OUT)
        return 0

    rows_all = []
    cells_dir = os.path.join(C.OUT, "cells")
    os.makedirs(cells_dir, exist_ok=True)
    done = set()
    if args.resume and os.path.isfile(os.path.join(C.OUT, "T1_series_paired.csv")):
        for r in C.read_csv_num(os.path.join(C.OUT, "T1_series_paired.csv")):
            done.add((r["model"], r["dataset"]))
            rows_all.append(r)
        C.log("  resume: %d 个 (model,dataset) 已完成" % len(done))

    for model in models:
        if model in C.DEFECTIVE:
            C.log("  gate: 拒绝 %s（目标级特征由缺陷加载器生成，主稿已撤除）" % model)
            continue
        for ds in datasets:
            if (model, ds) in done:
                continue
            if not os.path.isdir(os.path.join(C.FEAT_DET, ds, model)):
                C.log("  skip %s / %s（无特征目录）" % (model, ds))
                continue
            G = load_side(model, ds, "train_data", 0, args.seed, args.order)
            Q = load_side(model, ds, "val_data", maxq, args.seed, args.order,
                          vocab=(G["vocab"] if G else None))
            if G is None or Q is None:
                C.log("  skip %s / %s（split 不完整）" % (model, ds))
                continue
            res = score_cell(G, Q, args.rand_draws, args.seed, args.block,
                             args.device, args.randdrop_mode)
            nrows = _cell_rows(model, ds, res, G, Q, args.seed)
            rows_all += nrows
            _write_cache(ds, model, res, Q, G)
            s = [r for r in nrows if r["scope"] == "paired" and r["condition"] == "series"]
            n0 = [r for r in nrows if r["scope"] == "paired" and r["condition"] == "none"]
            if s and n0:
                C.log("  %-28s %-42s R@1 %.4f->%.4f  mAP %.4f->%.4f  "
                      "chance %.4f  randdrop %.4f"
                      % (model, ds, n0[0]["R1"], s[0]["R1"], n0[0]["mAP"], s[0]["mAP"],
                         s[0]["chance_mAP"],
                         s[0]["mAP_randdrop"] if isinstance(s[0]["mAP_randdrop"], float)
                         else float("nan")))
            else:
                C.log("  %-28s %-42s series_unavailable（%s）"
                      % (model, ds, C.grouping_unit(ds)))
            C.write_csv(os.path.join(C.OUT, "T1_series_paired.csv"), rows_all)

    rows_all = reconcile_unavailable(rows_all)
    keys = ["dataset", "model", "group", "scope", "condition", "series_definition",
            "grouping_unit", "n_query", "n_query_used", "n_query_no_positive",
            "share_query_no_positive", "n_gallery", "n_gallery_after", "R1", "R5",
            "mAP", "chance_R1", "chance_mAP", "chance_mAP_legacy", "excess_mAP",
            "R1_randdrop", "mAP_randdrop", "paired_dR1", "paired_dmAP", "reason"]
    C.write_csv(os.path.join(C.OUT, "T1_series_paired.csv"), rows_all, keys)

    if MISMATCH:
        C.write_csv(os.path.join(C.OUT, "T1_feature_row_mismatch.csv"), MISMATCH)
        C.log("  !! %d 处特征行数与裁剪文件数不一致，见 "
              "T1_feature_row_mismatch.csv" % len(MISMATCH))

    main_rows = make_main_table(rows_all, datasets, args.seed, args.n_boot,
                                    maxq, args.order)
    mk = ["dataset", "n_models", "grouping_unit", "n_gallery_before", "n_gallery_after",
          "share_query_with_positive", "R1_before", "R1_after", "dR1",
          "R1_chance_before", "R1_chance_after", "mAP_before", "mAP_after", "dmAP",
          "chance_mAP_before", "chance_mAP_after", "excess_mAP_before",
          "excess_mAP_after", "R1_randdrop", "mAP_randdrop", "dR1_ci_lo", "dR1_ci_hi",
          "dmAP_ci_lo", "dmAP_ci_hi", "n_resample_units"]
    C.write_csv(os.path.join(C.OUT, "T1_series_main.csv"), main_rows, mk)

    gs, meta = group_table(rows_all)
    C.write_csv(os.path.join(C.OUT, "T1_series_group.csv"), gs)
    ps = paired_summary(rows_all)
    C.write_csv(os.path.join(C.OUT, "T1_series_paired_summary.csv"), ps)

    _write_tex(main_rows)
    _write_report(args, models, datasets, main_rows, gs, meta, ps, rows_all, maxq)
    C.log("r19_01 done -> %s" % C.OUT)
    return 0


def _write_tex(main_rows):
    """booktabs 表。刻意压到 10 列：任务书允许"精简到 10 列以内"，
    完整的 24 列口径留在 T1_series_main.csv。CSV 是数据的唯一权威，表是它的投影。
    """
    header = ["Dataset", "unit", "Q* share", "R@1 none", "R@1 ser.", "dR@1",
              "mAP none", "mAP ser.", "mAP randdrop"]
    rows = []
    for r in main_rows:
        rows.append([
            _short_ds(r["dataset"]), _short_unit(r["grouping_unit"]),
            C.tex_num(r["share_query_with_positive"], 3),
            C.tex_num(r["R1_before"], 4), C.tex_num(r["R1_after"], 4),
            C.tex_num(r["dR1"], 4),
            C.tex_num(r["mAP_before"], 4), C.tex_num(r["mAP_after"], 4),
            C.tex_num(r["mAP_randdrop"], 4),
        ])
    note = ("All entries are scored on the fixed query set Q*: the queries that keep at "
            "least one same-class gallery crop after masking. \\texttt{none} is the "
            "submitted protocol; \\texttt{ser.} removes every gallery crop drawn from "
            "the temporal family of the query (acquisition sequence for VisDrone and "
            "UAVDT, source image for the static tiles NWPU-VHR-10 and RSOD; DOTA-v2.0 "
            "and TGRS-HRRSD carry no recoverable image list and are reported as "
            "unavailable). \\texttt{mAP randdrop} repeats the scoring after removing a "
            "random, class-composition-matched subset of the same size. "
            "\\texttt{Q* share} is the fraction of queries that keep a positive after "
            "masking and is model independent; the gallery size of every dataset is "
            "in \\texttt{T1\\_series\\_main.csv}. $d$ is "
            "\\texttt{series}$-$$\\texttt{none}$. Chance levels, bootstrap intervals "
            "and the $R@1$ chance columns are in "
            "\\texttt{T1\\_series\\_main.csv}. Fractions are on $[0,1]$.")
    C.write_tex(os.path.join(C.OUT, "tab_series_main.tex"), header, rows,
                colspec="llrrrrrrr", caption=(
                    "Object retrieval under same-sequence gallery masking."),
                label="tab:series", note=note)


def _short_unit(u):
    return {"series": "sequence", "source_image": "src. image",
            "series_unavailable": "unavail."}.get(str(u), str(u))


def _short_ds(ds):
    return (ds.replace("_cropped_objects_224", "")
            .replace("VisDrone2019-DET-COCO", "VisDrone")
            .replace("NWPU_VHR-10", "NWPU-VHR-10")
            .replace("TGRS-HRRSD", "TGRS-HRRSD"))


def _i(v):
    try:
        return "%d" % int(round(float(v)))
    except Exception:                                             # noqa: BLE001
        return "n/a"


def _write_report(args, models, datasets, main_rows, gs, meta, ps, rows_all, maxq):
    L = []
    L.append("# R19_01 序列屏蔽检索：口径、样本量与判读\n")
    L.append("随机种子 `%d`；行序 `%s`；每类查询上限 `%s`；模型数 `%d`。\n"
             % (args.seed, args.order, maxq or "全量", len(models)))
    L.append("## 1. 指标口径\n")
    L.append("- `R@1` / `mAP`：cosine 相似度排序，mAP 为逐查询 AP 的算术平均，"
             "AP 用非插值式（每个同类命中位的精确率求和 / 同类数）。")
    L.append("- 主表用 **paired 口径**：查询集合 Q\\* 固定为"
             "\"序列屏蔽后仍有至少一个同类候选\"的查询，`none` 与 `series` 都在 "
             "Q\\* 上算。全查询口径（零正样本查询按 0 计分）在 "
             "`T1_series_paired.csv` 的 `scope=all` 行。")
    L.append("- 机会水平：每个查询用自己的有效候选库重算。"
             "`E[R@k] = 1 - C(N-r,k)/C(N,k)`，"
             "`E[AP] = (H_N + (r-1)/(N-1)(N-H_N))/N`。"
             "**`chance_mAP_legacy` 列是 r00/r01 的 `(r+1)/(N+1)`，"
             "它不是随机排序下 AP 的期望，系统性偏低 1.5--2.6 倍（r 越稀有偏低越多）；"
             "与 r01 对账时看这一列，主表一律用精确式的 `chance_mAP`。**")
    L.append("- `d` 一律定义为 `series - none`，负值表示屏蔽后下降。")
    L.append("- **精确式与旧式在本文候选池上的实际差别**：六个检测集全量查询下，"
             "两式的 chance mAP 分别为 [0.078, 0.897]（均值 0.390）与 "
             "[0.077, 0.897]（均值 0.390），**最大差 0.0019**（NWPU 0.1261 vs 0.1243）。"
             "原因是这些数据集上每类候选很多（r/N 大），恰好落在两式重合的区间；"
             "差别只在稀有类上放大（N=100、r=1 时旧式偏低 2.6 倍）。"
             "故正文沿用归档值不致误，本包仍报精确式并列 `chance_mAP_legacy` 备查。")
    L.append("")
    L.append("## 2. 屏蔽单位\n")
    for ds in datasets:
        L.append("- `%s` -> `%s`" % (ds, C.grouping_unit(ds)))
    L.append("\nDOTA-v2.0 与 TGRS-HRRSD 的 `series` 不可用，原因是：\n")
    for k, v in C.NO_IMAGE_MAP.items():
        L.append("- `%s`：%s" % (k, v))
    L.append("\n这两行在 `T1_series_paired.csv` 里以 `condition=series_unavailable` "
             "出现，`T1_series_main.csv` 里对应列写 `n/a`，不参与任何均值。\n")
    L.append("## 3. 不确定性\n")
    L.append("整块 bootstrap 的重抽样单位是**采集序列**（VisDrone 视频前缀、"
             "UAVDT 序列号），静态切片数据集退化为**源影像 id**。做法是先把查询级"
             "配对差按单位平均，再对单位做 1000 次百分位重抽；模型是固定的，不重抽。"
             "单位数 < 5 时不出 CI，只报逐单位差值。\n")
    L.append("## 4. 主表\n")
    L.append("| dataset | unit | Q\\* share | R@1 none | R@1 series | dR@1 | "
             "mAP none | mAP series | dmAP | mAP randdrop | units |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in main_rows:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                 % (_short_ds(r["dataset"]), r["grouping_unit"],
                    C.tex_num(r["share_query_with_positive"], 3),
                    C.tex_num(r["R1_before"], 4), C.tex_num(r["R1_after"], 4),
                    C.tex_num(r["dR1"], 4), C.tex_num(r["mAP_before"], 4),
                    C.tex_num(r["mAP_after"], 4), C.tex_num(r["dmAP"], 4),
                    C.tex_num(r["mAP_randdrop"], 4), str(r["n_resample_units"])))
    L.append("")
    L.append("配对差的 95% CI（单位级百分位 bootstrap，1000 次）：\n")
    L.append("| dataset | dR@1（查询等权） | 单位等权 dR@1 | dR@1 CI | "
             "dmAP（查询等权） | 单位等权 dmAP | dmAP CI | 单位数 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in main_rows:
        L.append("| %s | %s | %s | [%s, %s] | %s | %s | [%s, %s] | %s |"
                 % (_short_ds(r["dataset"]), C.tex_num(r["dR1"], 4),
                    C.tex_num(r.get("_uw_dR1"), 4),
                    C.tex_num(r["dR1_ci_lo"], 4), C.tex_num(r["dR1_ci_hi"], 4),
                    C.tex_num(r["dmAP"], 4), C.tex_num(r.get("_uw_dmAP"), 4),
                    C.tex_num(r["dmAP_ci_lo"], 4), C.tex_num(r["dmAP_ci_hi"], 4),
                    str(r["n_resample_units"])))
    L.append("")
    L.append("**CI 的估计量与点估计同量**：重抽样单位是采集序列，但每次重抽内部"
             "仍按查询数加权平均（`Σw·d/Σw`），所以区间对应的是**查询等权**配对差，"
             "与表里的 `dR1`/`dmAP` 是同一个估计量，点估计必然落在区间内。"
             "`dR1_unitweighted`/`dmAP_unitweighted` 另给一列"
             "\"每个采集序列一票\"的等权版本作对照；两者不等时不要混用："
             "正文引区间就用查询等权那一列，引序列等权的点估计就不能配这个区间。\n")
    L.append("## 4b. 两种加权方式并列\n")
    L.append("| dataset | dR@1 查询等权 | dR@1 单位等权 | dR@1 CI（查询等权） | "
             "dmAP 查询等权 | dmAP 单位等权 | dmAP CI | 单位数 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in main_rows:
        L.append("| %s | %s | %s | [%s, %s] | %s | %s | [%s, %s] | %s |"
                 % (_short_ds(r["dataset"]), C.tex_num(r["dR1"], 4),
                    C.tex_num(r.get("dR1_unitweighted"), 4),
                    C.tex_num(r["dR1_ci_lo"], 4), C.tex_num(r["dR1_ci_hi"], 4),
                    C.tex_num(r["dmAP"], 4),
                    C.tex_num(r.get("dmAP_unitweighted"), 4),
                    C.tex_num(r["dmAP_ci_lo"], 4), C.tex_num(r["dmAP_ci_hi"], 4),
                    str(r["n_resample_units"])))
    L.append("")
    L.append("## 5. 组排序是否变化\n")
    L.append("- 屏蔽前（按 mAP）：%s" % meta["order_before"])
    L.append("- 屏蔽后（按 mAP）：%s" % meta["order_after"])
    L.append("- 是否同序：**%s**；逆序对数 %d；对调的组合：%s"
             % ("是" if meta["same_order"] else "否", meta["n_inversions"],
                meta["swapped"]))
    L.append("")
    L.append("## 6. 模型级分布（配对口径）\n")
    L.append("| dataset | n | dR@1 median | dR@1 IQR | dmAP median | dmAP IQR | dR@1<0 的模型数 |")
    L.append("|---|---|---|---|---|---|---|")
    for r in ps:
        L.append("| %s | %s | %s | [%s, %s] | %s | [%s, %s] | %s |"
                 % (_short_ds(r["dataset"]), r["n_models"],
                    C.tex_num(r["dR1_median"], 4),
                    C.tex_num(r["dR1_q1"], 4), C.tex_num(r["dR1_q3"], 4),
                    C.tex_num(r["dmAP_median"], 4),
                    C.tex_num(r["dmAP_q1"], 4), C.tex_num(r["dmAP_q3"], 4),
                    str(r["n_negative_dR1"])))
    L.append("")
    L.append("## 7. 判读\n")
    L.append("1. `series` 与 `randdrop` 的差是序列泄漏的**净**证据。"
             "若两者接近，说明屏蔽的后果主要是候选库缩水 + 类别构成变化，"
             "而不是同序列重复；只有 `series` 明显低于 `randdrop` 才能说同序列效应存在。")
    L.append("2. `R1_after` 减去 `R1_chance_after` 才是屏蔽后仍保留的可判别性；"
             "只看 `R1_after` 会把机会水平的上升误读成性能保持。")
    L.append("3. 查询集合固定（Q\\*）才能让 `dR1` 是同一批查询上的配对差；"
             "全查询口径会把\"屏蔽后失去正样本\"和\"屏蔽后仍可判别\"混在一起。")
    L.append("")
    L.append("## 8. 局限\n")
    L.append("- 序列键来自 COCO `images.file_name` 的前缀。若原始文件名本身不含"
             "序列语义（例如重命名过的导出），该键会退化成近似随机分组，"
             "此时 `series` 与 `randdrop` 的差应接近 0。")
    L.append("- NWPU-VHR-10 与 RSOD 没有采集序列，`series` 条件等于同源影像屏蔽，"
             "列 `series_definition` 已标注 `source_image_fallback`，"
             "正文引用时不能写成\"时序泄漏\"。")
    L.append("- bootstrap 只覆盖查询抽样不确定性，不覆盖 checkpoint 抽样；"
             "跨模型的推断请用 `T1_series_paired_summary.csv` 的 median/IQR，"
             "或另做模型层的符号检验（n = 模型数）。")
    if MISMATCH:
        L.append("## 9. 数据完整性警告（必须先处理）\n")
        L.append("以下 (split, dataset, model, class) 的**特征行数与裁剪文件数不一致**。"
                 "屏蔽键是从裁剪文件名回溯出来的，行数对不上时，"
                 "超出的那些行无法归属到具体文件名，本脚本取两者较小值。"
                 "受影响的数据集，其 `series`/`source` 掩码只能算近似。\n")
        L.append("| split | dataset | model | class | 特征行 | 裁剪文件 | 采用 | 处理 |")
        L.append("|---|---|---|---|---|---|---|---|")
        seen = set()
        for m in MISMATCH:
            k = (m["split"], m["dataset"], m["class"])
            if k in seen:
                continue
            seen.add(k)
            L.append("| %s | %s | %s | %s | %d | %d | %d | %s |"
                     % (m["split"], m["dataset"], m["model"], m["class"],
                        m["n_feature_rows"], m["n_crop_files"], m["n_used"],
                        m["attribution"]))
        L.append("\n完整列表（含每个 model）见 `T1_feature_row_mismatch.csv`。\n")
    L.append("- 若 `--max-queries-per-class` 非 0，查询是每类随机抽样；"
             "抽样改变了 N 与 r，机会水平随之重算，但**不同上限之间的绝对值不可直接比较**。\n")
    with open(os.path.join(C.OUT, "R19_01_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    C.log("  wrote R19_01_report.md")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
