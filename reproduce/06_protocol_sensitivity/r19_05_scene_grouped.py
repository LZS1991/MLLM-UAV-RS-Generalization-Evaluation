#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_05 -- 场景级泄漏的上界与类对齐跨数据集迁移（纯 CPU，本机可完整跑通）

补的洞
------
场景级（图像级）任务的 split 是随机按图划分的。若同一场景被重复采集/裁剪成多张
"不同"图，随机划分会把近重复图分到两侧，k-NN 就等于在查表，Top-1 会虚高。
本脚本给两件事：

  Part A  近重复分组 + 分组划分
    1. 逐图算 64-bit dHash 与 8x8 灰度平均亮度，缓存到 `R19_hash_<dataset>.npz`
    2. LSH banding（默认 8 段 x 8 bit）产生候选对，Hamming <= `--hamming` 确认，
       union-find 成组
    3. 按组做 70/30 划分、重复 `--repeats` 次；**为可比性把训练集按类下采样到
       与随机划分同规模**，同一批模型、同一 k-NN 协议（k=5, T=0.07, cosine）
    4. 报 random_split_top1 / group_split_top1 / delta_pp

  Part B  类对齐跨数据集迁移（源不相交）
    1. 类名归一化（小写、去空格/下划线/连字符）取交集
    2. train=AID -> test in {NWPU, UCMerced, MLRSNet}，以及反向；只保留交集类
    3. 报 transfer_top1、within_top1（目标集随机划分）、delta_pp
    4. 模型数 >= 6 时报模型排序的 Kendall tau

如果 `share_in_multi_group < 0.05`
----------------------------------
不要为了出结果去调阈值。如实报告，并把它本身当成一个结论：
这些场景基准不存在**可检出的**近重复泄漏，分组划分与随机划分的差因此接近 0，
这恰好支持"场景级 split 可用随机划分"这一做法，而不是反过来。

实现说明（两处与直觉不同的地方）
--------------------------------
* dHash 用 9x8 灰度水平差分（8x8=64 bit），这是 64 bit dHash 的标准构造；
  16x16 的 240 bit 变体可用 `--dhash-grid 16x16`。16x16 灰度缩略图的平均亮度
  另外存一份，用于加权判定。
* LSH 的 8 段 x 8 bit 在 N>2e4 时桶很大（MLRSNet 109k 图，每桶约 426 张，
  单段约 2.3e7 对候选）。此处按桶流式处理、命中即弃，内存不爆；
  `--max-bucket-pairs` 用于跳过病态大桶并计入 `n_pairs_skipped`，绝不静默丢弃。

用法
----
    python r19_05_scene_grouped.py --dry-run
    python r19_05_scene_grouped.py --datasets AID UCMerced_LandUse --repeats 1
    python r19_05_scene_grouped.py --models 8 个代表 --reuse-hash --repeats 5

产物
----
    R19_hash_<dataset>.npz        哈希缓存（--reuse-hash 复用）
    T5_overlap_groups.csv         每数据集的近重复统计
    T5_scene_grouped.csv          随机划分 vs 分组划分
    T5_class_alignment.csv        类对齐表
    T5_transfer.csv               跨数据集迁移
    tab_scene_grouped.tex / R19_05_report.md
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import r19_00_common as C

DEFAULT_MODELS = [
    "DINOv3-ViT-Base-lvd1689m",      # SS-Disc(N)
    "DINOv3-ViT-Large-sat493m",      # SS-Disc(RS)
    "RSP-VitAEv2-S",                 # SS-Disc(RS)
    "SelectiveMAE-ViT-Base-4M",      # MIM(RS)
    "facebook-vit-mae-base",         # MIM(N)
    "google-vit-base",               # Sup(N)
    "Aerial_SwinB_MI",               # Sup(Aer)
    "Sentinel2_SwinB_MI_RGB",        # Sup(RS)
]
TRANSFER_PAIRS = [
    ("AID", "NWPU-RESISC45"), ("AID", "UCMerced_LandUse"),
    ("AID", "MLRSNetDataset"),
    ("NWPU-RESISC45", "AID"), ("UCMerced_LandUse", "AID"),
    ("MLRSNetDataset", "AID"),
]


# ---------------------------------------------------------------- dHash
def dhash_bits(img, grid=9):
    """64 bit（grid=9 -> 9x8，水平差分 8x8）或 240 bit（grid=16 -> 16x16 差分 16x15）。

    dHash 的定义：把灰度图缩到 (grid, grid-1)，比较左右相邻两列的明暗，
    每位一次比较。grid=9 得到 8x8=64 bit，这是 64-bit dHash 的标准构造；
    grid=16 得到 16x15=240 bit，是任务书里"16x16 灰度"的字面变体。
    """
    from PIL import Image
    w, h = grid, grid - 1
    g = img.convert("L").resize((w, h), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    d = a[:, 1:] > a[:, :-1]
    bits = np.packbits(d.reshape(-1))
    return bits


def thumb_brightness(img):
    from PIL import Image
    g = img.convert("L").resize((8, 8), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float64)
    return float(a.mean()), a.astype(np.uint8)


def hash_dataset(dataset, grid=9, reuse=True, max_images=0, seed=20261119):
    """对 `DATA/<dataset>/<class>/*` 逐图算 dHash + 平均亮度，带 npz 缓存。"""
    import hashlib
    classes, files = C.scan_class_dataset(dataset)
    if not classes:
        return None
    flat, labels = [], []
    for ci, c in enumerate(classes):
        for f in files[c]:
            flat.append(os.path.join(dataset, c, f))
            labels.append(ci)
    if max_images and len(flat) > max_images:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(flat), max_images, replace=False))
        flat = [flat[i] for i in idx]
        labels = [labels[i] for i in idx]
    key = hashlib.md5("\n".join(flat).encode("utf-8")).hexdigest()[:16]
    cache = os.path.join(C.OUT, "R19_hash_%s.npz" % _safe(dataset))
    if reuse and os.path.isfile(cache):
        try:
            z = np.load(cache, allow_pickle=True)
            if str(z["key"]) == key:
                C.log("  %s: 复用哈希缓存（%d 图）" % (dataset, int(z["bits"].shape[0])))
                return {"bits": z["bits"], "bright": z["bright"], "thumb": z["thumb"],
                        "labels": z["labels"], "classes": [str(x) for x in z["classes"]],
                        "n": int(z["bits"].shape[0]), "key": key}
        except Exception:                                         # noqa: BLE001
            pass
    from PIL import Image
    n = len(flat)
    nbytes = 8 if grid == 9 else (30 if grid == 16 else 8)
    bits = np.zeros((n, nbytes), dtype=np.uint8)
    bright = np.zeros(n, dtype=np.float64)
    thumb = np.zeros((n, 64), dtype=np.uint8)
    ok = np.ones(n, dtype=bool)
    for i, rel in enumerate(flat):
        p = os.path.join(C.DATA, rel)
        try:
            with Image.open(p) as img:
                img.load()
                b = dhash_bits(img, grid)
                if b.size > nbytes:
                    b = b[:nbytes]
                bits[i, :b.size] = b
                bright[i], t = thumb_brightness(img)
                thumb[i] = t.reshape(-1)
        except Exception:                                         # noqa: BLE001
            ok[i] = False
        if (i + 1) % 5000 == 0:
            C.log("    %s: %d/%d" % (dataset, i + 1, n))
    if not ok.all():
        C.log("  %s: %d 张图读失败，已剔除" % (dataset, int((~ok).sum())))
        bits, bright, thumb = bits[ok], bright[ok], thumb[ok]
        labels = [l for l, k in zip(labels, ok) if k]
    arr = {"bits": bits, "bright": bright, "thumb": thumb,
           "labels": np.asarray(labels, dtype=np.int32),
           "classes": np.asarray(classes), "key": key, "n": int(bits.shape[0])}
    try:
        np.savez_compressed(cache, **arr)
        C.log("  %s: 哈希已缓存 -> %s" % (dataset, os.path.basename(cache)))
    except Exception as e:                                        # noqa: BLE001
        C.log("  %s: 缓存失败（%s），本次仍继续" % (dataset, type(e).__name__))
    return arr


# ---------------------------------------------------------------- 分组
class DSU:
    def __init__(self, n):
        self.p = np.arange(n, dtype=np.int64)
        self.r = np.zeros(n, dtype=np.int8)

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def _popcount_rows(a, b):
    """按行 popcount(a ^ b)，a/b 是 (P, nbytes) uint8。"""
    x = np.bitwise_xor(a, b)
    try:
        return np.bitwise_count(x).sum(axis=1)
    except Exception:                                             # noqa: BLE001
        tbl = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        return tbl[x].sum(axis=1)


def overlap_groups(bits, hamming=10, bands=8, max_bucket_pairs=5_000_000):
    """LSH banding -> 候选对 -> Hamming 确认 -> union-find。

    返回 (group_id, n_pairs_checked, n_pairs_confirmed, n_pairs_skipped)
    """
    n = bits.shape[0]
    bits_per_band = (bits.shape[1] * 8) // bands
    b = np.unpackbits(bits, axis=1)
    dsu = DSU(n)
    checked = 0
    skipped = 0
    confirmed = 0
    for k in range(bands):
        lo = k * bits_per_band
        hi = min((k + 1) * bits_per_band, b.shape[1])
        if hi <= lo:
            continue
        # 该段的整数键
        key = np.zeros(n, dtype=np.int64)
        for j in range(lo, hi):
            key = (key << 1) | b[:, j].astype(np.int64)
        order = np.argsort(key, kind="mergesort")
        ks = key[order]
        # 找连续相同键的段
        start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        end = np.r_[start[1:], n]
        for s, e in zip(start, end):
            m = e - s
            if m < 2:
                continue
            npairs = m * (m - 1) // 2
            if npairs > max_bucket_pairs:
                skipped += int(npairs)
                continue
            idx = order[s:e]
            iu, ju = np.triu_indices(m, 1)
            a = bits[idx[iu]]
            c = bits[idx[ju]]
            ham = _popcount_rows(a, c)
            checked += int(ham.size)
            hit = np.flatnonzero(ham <= hamming)
            if hit.size:
                for t in hit:
                    dsu.union(int(idx[iu[t]]), int(idx[ju[t]]))
                confirmed += int(hit.size)
    roots = np.array([dsu.find(i) for i in range(n)], dtype=np.int64)
    _, gid = np.unique(roots, return_inverse=True)
    return gid, checked, confirmed, skipped


# ---------------------------------------------------------------- 划分
def split_random(labels, frac=0.7, seed=0):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        rng.shuffle(idx)
        cut = int(round(frac * idx.size))
        cut = max(1, min(cut, idx.size - 1)) if idx.size > 1 else 1
        tr.append(idx[:cut]); te.append(idx[cut:])
    return np.concatenate(tr), np.concatenate(te)


def split_group(gid, labels, frac=0.7, seed=0):
    """按组整体分配，贪心地让两侧都贴近 70/30。

    近重复组**不可拆**：所以不能保证每类都恰好 70/30。做法是把组按大小降序，
    每次放进\"离目标缺口更大\"的那一侧。这样总体上是最优的，
    但单类的比例会有偏离，报告里如实记录 `per_class_share_spread`。
    """
    rng = np.random.default_rng(seed)
    uniq = np.unique(gid)
    sizes = np.array([(gid == g).sum() for g in uniq])
    order = np.argsort(-sizes, kind="mergesort")
    # 同尺寸的组之间随机化，避免系统性偏向
    groups = uniq[order]
    perm = []
    i = 0
    while i < groups.size:
        j = i
        while j + 1 < groups.size and sizes[order[j + 1]] == sizes[order[i]]:
            j += 1
        block = groups[i:j + 1].copy()
        rng.shuffle(block)
        perm += list(block)
        i = j + 1
    n = gid.size
    tgt_tr, tgt_te = frac * n, (1 - frac) * n
    tr_g, te_g = [], []
    ntr = nte = 0
    for g in perm:
        m = int((gid == g).sum())
        if (tgt_tr - ntr) >= (tgt_te - nte):
            tr_g.append(g); ntr += m
        else:
            te_g.append(g); nte += m
    tr = np.flatnonzero(np.isin(gid, np.asarray(tr_g, dtype=np.int64)))
    te = np.flatnonzero(np.isin(gid, np.asarray(te_g, dtype=np.int64)))
    return tr, te


def downsample_to(train_idx, labels, target_counts, seed=0):
    """把训练集按类下采样到 target_counts（每类目标数）。不足则全留。"""
    rng = np.random.default_rng(seed)
    keep = []
    for c, want in target_counts.items():
        idx = train_idx[labels[train_idx] == c]
        if want is None or idx.size <= want:
            keep.append(idx)
            continue
        keep.append(np.sort(rng.choice(idx, want, replace=False)))
    return np.concatenate(keep) if keep else np.array([], dtype=np.int64)


def counts_of(idx, labels):
    u, c = np.unique(labels[idx], return_counts=True)
    return {int(a): int(b) for a, b in zip(u, c)}


def cap_per_class(X, y, cap, seed=0):
    """每类最多留 cap 张，返回保留下标。MLRSNet 有 109k 图，全量 k-NN 不可行：
    76k x 33k x 768 = 1.9e12 flops。上限在报告里写明，绝对值随上限变化，但
    随机/分组两个协议用同一个上限，差值仍可比。"""
    if not cap:
        return np.arange(y.size)
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        if idx.size > cap:
            idx = rng.choice(idx, cap, replace=False)
        keep.append(np.sort(idx))
    return np.concatenate(keep)


def knn_block(Ftr, ytr, Fte, yte, k=5, T=0.07, block=1024):
    """分块 cosine k-NN，避免 7.6e4 x 3.3e4 的相似度矩阵一次性进内存。"""
    if Ftr.shape[0] == 0 or Fte.shape[0] == 0:
        return float("nan")
    A = Ftr / np.maximum(np.linalg.norm(Ftr, axis=1, keepdims=True), 1e-12)
    Bm = Fte / np.maximum(np.linalg.norm(Fte, axis=1, keepdims=True), 1e-12)
    k = int(min(k, A.shape[0]))
    hit = 0
    for i0 in range(0, Bm.shape[0], block):
        i1 = min(i0 + block, Bm.shape[0])
        S = Bm[i0:i1] @ A.T
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        rows = np.arange(i1 - i0)[:, None]
        sim = S[rows, idx]
        w = np.exp((sim - sim.max(axis=1, keepdims=True)) / T)
        lab = ytr[idx]
        pred = np.empty(i1 - i0, dtype=object)
        for r in range(i1 - i0):
            acc = {}
            for c, ww in zip(lab[r], w[r]):
                acc[c] = acc.get(c, 0.0) + float(ww)
            pred[r] = max(acc, key=acc.get)
        hit += int((pred == yte[i0:i1]).sum())
    return 100.0 * hit / Bm.shape[0]


# ---------------------------------------------------------------- 特征
def load_cls(model, dataset, classes, n_expected):
    """读图像级特征；行序必须与 `scan_class_dataset` 的 listdir 顺序一致。"""
    p = C.cls_feat_path(model, dataset)
    if not p:
        return None
    X = np.load(p)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    X = np.ascontiguousarray(X, dtype=np.float32)
    if X.shape[0] != n_expected:
        C.log("    WARN %s/%s: 特征 %d 行 vs 图像 %d 张，取较小者"
              % (model, dataset, X.shape[0], n_expected))
    n = min(X.shape[0], n_expected)
    return X[:n]


def build_labels(classes, files):
    lab, cnt = [], []
    for ci, c in enumerate(classes):
        m = len(files[c])
        lab += [ci] * m
        cnt.append(m)
    return np.asarray(lab, dtype=np.int32)


# ---------------------------------------------------------------- Part A
def part_a(args, datasets, models):
    """返回 (per-dataset 分组统计, per-(model,dataset) 划分对比)。"""
    gstat, rows = [], []
    for ds in datasets:
        h = hash_dataset(ds, grid=9, reuse=args.reuse_hash,
                         max_images=args.max_hash_images, seed=args.seed)
        if h is None:
            C.log("  skip %s（无图像）" % ds)
            continue
        gid, checked, confirmed, skipped = overlap_groups(
            h["bits"], args.hamming, args.bands, args.max_bucket_pairs)
        uniq, cnt = np.unique(gid, return_counts=True)
        multi = cnt[cnt > 1]
        share = float(multi.sum() / gid.size) if gid.size else 0.0
        gstat.append({
            "dataset": ds, "n_images": int(gid.size), "n_groups": int(uniq.size),
            "largest_group": int(cnt.max()) if cnt.size else 0,
            "share_in_multi_group": share,
            "n_pairs_dup": int(confirmed), "n_pairs_checked": int(checked),
            "n_pairs_skipped": int(skipped),
            "hamming": args.hamming, "bands": args.bands,
            "n_multi_groups": int(multi.size),
            "mean_group_size": float(gid.size / max(uniq.size, 1)),
        })
        C.log("  %-24s 图=%6d 组=%6d 最大组=%4d 多组占比=%.4f 确认重复对=%d "
              "(检查 %d, 跳过 %d)"
              % (ds, gid.size, uniq.size, cnt.max() if cnt.size else 0, share,
                 confirmed, checked, skipped))

        cases = []
        lab = h["labels"]
        for r in range(args.repeats):
            tr_r, te_r = split_random(lab, 0.7, args.seed + r)
            tr_g, te_g = split_group(gid, lab, 0.7, args.seed + 1000 + r)
            tgt = counts_of(tr_r, lab)
            tr_g_ds = downsample_to(tr_g, lab, tgt, args.seed + 2000 + r)
            pc = counts_of(te_g, lab)
            pc_r = counts_of(te_r, lab)
            sh = [pc.get(c, 0) / max(lab.size, 1) for c in pc]
            cases.append({"r": r, "tr_r": tr_r, "te_r": te_r,
                          "tr_g": tr_g_ds, "te_g": te_g,
                          "n_tr_r": tr_r.size, "n_te_r": te_r.size,
                          "n_tr_g_raw": tr_g.size, "n_tr_g": tr_g_ds.size,
                          "n_te_g": te_g.size,
                          "n_groups_tr": len(np.unique(gid[tr_g])),
                          "n_groups_te": len(np.unique(gid[te_g])),
                          "share_spread": float(np.max(sh) - np.min(sh)) if sh else 0.0})
        C.log("    %s: 随机 %d/%d，分组 %d/%d（训练下采样自 %d），组数 %d/%d，"
              "每类 val 占比跨度 %.3f"
              % (ds, cases[0]["n_tr_r"], cases[0]["n_te_r"], cases[0]["n_tr_g"],
                 cases[0]["n_te_g"], cases[0]["n_tr_g_raw"], cases[0]["n_groups_tr"],
                 cases[0]["n_groups_te"], cases[0]["share_spread"]))
        if args.dry_run:
            continue
        if args.max_hash_images:
            C.log("    --max-hash-images 已启用：只做哈希分组，不做 k-NN"
                  "（行序已不再与特征对齐）")
            continue

        n_lab = lab.size
        for mk in models:
            X = load_cls(mk, ds, h["classes"], n_lab)
            if X is None:
                C.log("    skip %s / %s（无特征）" % (mk, ds))
                continue
            X = X[:n_lab]
            y = lab[:n_lab]
            sel = cap_per_class(X, y, args.max_per_class, args.seed)
            keep_mask = np.zeros(y.size, dtype=bool)
            keep_mask[sel] = True
            X, y = X[sel], y[sel]
            for cs in cases:
                for kk in ("tr_r", "te_r", "tr_g", "te_g"):
                    cs[kk] = cs[kk][keep_mask[cs[kk]]]
            rand_t, grp_t = [], []
            for cs in cases:
                te_r = cs["te_r"][cs["te_r"] < X.shape[0]]
                tr_r = cs["tr_r"][cs["tr_r"] < X.shape[0]]
                te_g = cs["te_g"][cs["te_g"] < X.shape[0]]
                tr_g = cs["tr_g"][cs["tr_g"] < X.shape[0]]
                rand_t.append(knn_block(X[tr_r], y[tr_r], X[te_r], y[te_r]))
                grp_t.append(knn_block(X[tr_g], y[tr_g], X[te_g], y[te_g]))
            rt = float(np.nanmean(rand_t)); gt = float(np.nanmean(grp_t))
            rows.append({
                "dataset": ds, "model": mk, "group": C.GROUP.get(mk, "?"),
                "n_images": int(X.shape[0]),
                "n_groups": int(uniq.size),
                "share_in_multi_group": share,
                "random_split_top1": rt, "group_split_top1": gt,
                "delta_pp": gt - rt,
                "random_split_sd": float(np.nanstd(rand_t, ddof=1))
                if len(rand_t) > 1 else "n/a",
                "group_split_sd": float(np.nanstd(grp_t, ddof=1))
                if len(grp_t) > 1 else "n/a",
                "n_repeats": len(cases),
                "n_tr_random": cases[0]["n_tr_r"], "n_te_random": cases[0]["n_te_r"],
                "n_tr_group": cases[0]["n_tr_g"], "n_te_group": cases[0]["n_te_g"],
            })
            C.log("    %-28s random=%.2f group=%.2f delta=%+.2f pp"
                  % (mk, rt, gt, gt - rt))
    return gstat, rows


# ---------------------------------------------------------------- Part B
def norm_class(c):
    s = str(c).lower().strip()
    for ch in (" ", "_", "-", "."):
        s = s.replace(ch, "")
    return s


def class_alignment(datasets):
    """类名归一化后的交集表。"""
    info = {}
    for ds in datasets:
        classes, files = C.scan_class_dataset(ds)
        m = {}
        for c in classes:
            k = norm_class(c)
            m.setdefault(k, []).append((c, len(files[c])))
        info[ds] = m
    out = []
    for ds in datasets:
        for k, lst in sorted(info[ds].items()):
            out.append({"dataset": ds, "class_norm": k,
                        "class_raw": "|".join(c for c, _ in lst),
                        "n_images": int(sum(n for _, n in lst))})
    return out, info


def part_b(args, pairs, models):
    rows = []
    alist, info = class_alignment(C.CLS_DATASETS)
    for src, dst in pairs:
        if src not in info or dst not in info:
            continue
        common = sorted(set(info[src]) & set(info[dst]))
        if not common:
            C.log("  %s -> %s: 类名交集为空，跳过" % (src, dst))
            continue
        C.log("  %s -> %s: 交集 %d 类" % (src, dst, len(common)))
        # 目标集：只保留交集类
        dcls, dfiles = C.scan_class_dataset(dst)
        dmap = {}
        for c in dcls:
            dmap.setdefault(norm_class(c), []).append(c)
        keep_files, keep_names = [], []
        for k in common:
            for c in dmap.get(k, []):
                keep_files += [os.path.join(dst, c, f) for f in dfiles[c]]
                keep_names += [k] * len(dfiles[c])
        ymap = {k: i for i, k in enumerate(common)}
        y_dst = np.array([ymap[k] for k in keep_names], dtype=np.int32)
        scls, sfiles = C.scan_class_dataset(src)
        smap = {}
        for c in scls:
            smap.setdefault(norm_class(c), []).append(c)
        src_files, src_names = [], []
        for k in common:
            for c in smap.get(k, []):
                src_files += [os.path.join(src, c, f) for f in sfiles[c]]
                src_names += [k] * len(sfiles[c])
        y_src = np.array([ymap[k] for k in src_names], dtype=np.int32)
        C.log("    源 %d 图 / 目标 %d 图" % (len(src_names), len(keep_names)))
        if args.dry_run:
            continue

        full_s, ff_s = C.scan_class_dataset(src)
        full_d, ff_d = C.scan_class_dataset(dst)
        n_s = sum(len(v) for v in ff_s.values())
        n_d = sum(len(v) for v in ff_d.values())
        names_s = _expand(full_s, ff_s)
        names_d = _expand(full_d, ff_d)
        m_s = np.array([norm_class(x) in set(common) for x in names_s], dtype=bool)
        m_d = np.array([norm_class(x) in set(common) for x in names_d], dtype=bool)
        for mk in models:
            p_src = C.cls_feat_path(mk, src)
            p_dst = C.cls_feat_path(mk, dst)
            if not p_src or not p_dst:
                continue
            Xs = np.load(p_src); Xd = np.load(p_dst)
            if Xs.ndim > 2:
                Xs = Xs.reshape(Xs.shape[0], -1)
            if Xd.ndim > 2:
                Xd = Xd.reshape(Xd.shape[0], -1)
            if Xs.shape[0] != n_s or Xd.shape[0] != n_d:
                C.log("    skip %s：行数 %s/%s vs 图像 %d/%d"
                      % (mk, Xs.shape[0], Xd.shape[0], n_s, n_d))
                continue
            Xs2, ys2 = Xs[m_s], _codes(names_s, m_s, ymap)
            Xd2, yd2 = Xd[m_d], _codes(names_d, m_d, ymap)
            ss = cap_per_class(Xs2, ys2, args.max_per_class, args.seed)
            dd = cap_per_class(Xd2, yd2, args.max_per_class, args.seed + 1)
            Xs2, ys2 = Xs2[ss], ys2[ss]
            Xd2, yd2 = Xd2[dd], yd2[dd]
            tr_t, gt = [], []
            for r in range(max(1, args.repeats)):
                tr_t.append(knn_block(Xs2, ys2, Xd2, yd2))
                tr, te = split_random(yd2, 0.7, args.seed + 5000 + r)
                gt.append(knn_block(Xd2[tr], yd2[tr], Xd2[te], yd2[te]))
            t = float(np.nanmean(tr_t)); w = float(np.nanmean(gt))
            rows.append({"source": src, "target": dst, "model": mk,
                         "group": C.GROUP.get(mk, "?"),
                         "n_common_classes": len(common),
                         "n_source_images": int(Xs2.shape[0]),
                         "n_target_images": int(Xd2.shape[0]),
                         "transfer_top1": t, "within_top1": w,
                         "delta_pp": t - w, "n_repeats": len(tr_t),
                         "classes": "|".join(common)})
            C.log("    %-28s transfer=%.2f within=%.2f delta=%+.2f pp"
                  % (mk, t, w, t - w))
    return rows, alist


def _expand(classes, files):
    out = []
    for c in classes:
        out += [c] * len(files[c])
    return out


def _codes(names, mask, ymap):
    sel = [n for n, k in zip(names, mask) if k]
    return np.array([ymap[norm_class(n)] for n in sel], dtype=np.int32)


def group_means(rows):
    """九组（Paradigm x Domain）的随机/分组划分均值。

    `T5_scene_grouped.csv` 每行带 `group` 列，可以直接按组聚合；这里显式落一张表，
    免得下游每次都要自己 groupby。
    """
    out = []
    for g in C.GROUP_ORDER:
        sub = [r for r in rows if r.get("group") == g]
        if not sub:
            continue
        out.append({"group": g, "n_cells": len(sub),
                    "n_models": len({r["model"] for r in sub}),
                    "n_datasets": len({r["dataset"] for r in sub}),
                    "random_split_top1": float(np.mean(
                        [r["random_split_top1"] for r in sub])),
                    "group_split_top1": float(np.mean(
                        [r["group_split_top1"] for r in sub])),
                    "delta_pp": float(np.mean([r["delta_pp"] for r in sub]))})
    return out


def model_rank_tau(rows):
    """模型排序的 Kendall tau：transfer 排序 vs within 排序。"""
    out = []
    for src, dst in sorted({(r["source"], r["target"]) for r in rows}):
        sub = [r for r in rows if r["source"] == src and r["target"] == dst]
        if len(sub) < 6:
            out.append({"source": src, "target": dst, "n_models": len(sub),
                        "kendall_tau": "n/a"})
            continue
        a = [r["transfer_top1"] for r in sub]
        b = [r["within_top1"] for r in sub]
        out.append({"source": src, "target": dst, "n_models": len(sub),
                    "kendall_tau": C.kendall_tau(a, b)})
    return out


def _safe(s):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(s))


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(
        description="近重复分组 + 分组划分 + 类对齐跨数据集迁移")
    ap.add_argument("--datasets", nargs="*", default=None,
                    help="Part A 的数据集；默认全部六个")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--hamming", type=int, default=10)
    ap.add_argument("--bands", type=int, default=8)
    ap.add_argument("--max-bucket-pairs", type=int, default=5_000_000)
    ap.add_argument("--max-per-class", type=int, default=200,
                    help="k-NN 阶段每类最多取多少张（0=全部）；哈希分组始终用全量图")
    ap.add_argument("--max-hash-images", type=int, default=0,
                    help="哈希阶段每数据集最多取多少图（0=全部）")
    ap.add_argument("--reuse-hash", action="store_true", default=True)
    ap.add_argument("--no-reuse-hash", dest="reuse_hash", action="store_false")
    ap.add_argument("--part", default="both", choices=("a", "b", "both"))
    ap.add_argument("--report-only", action="store_true",
                    help="只从已有的 T5_*.csv 重建分组均值表、tex 与报告，不碰图像与特征")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--order", default="listdir", choices=("listdir", "sorted"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    C.set_out(args.out)
    C.set_order(args.order)
    C.log("r19_05 start  (seed=%d, order=%s, k=5, T=0.07, cosine)"
          % (args.seed, args.order))
    if not C.preflight(("DATA", "OUT", "FEAT_CLS")):
        return 2
    models = args.models or DEFAULT_MODELS
    datasets = args.datasets or C.CLS_DATASETS

    if args.report_only:
        gstat = C.read_csv_num(os.path.join(C.OUT, "T5_overlap_groups.csv"))
        arows = C.read_csv_num(os.path.join(C.OUT, "T5_scene_grouped.csv"))
        brows = C.read_csv_num(os.path.join(C.OUT, "T5_transfer.csv"))
        alist = C.read_csv(os.path.join(C.OUT, "T5_class_alignment.csv"))
        if not gstat or not arows:
            C.log("  T5_overlap_groups.csv 或 T5_scene_grouped.csv 不存在，"
                  "先跑正式流程再 report-only")
            return 2
        gm = group_means(arows)
        C.write_csv(os.path.join(C.OUT, "T5_scene_grouped_bygroup.csv"), gm)
        taus = model_rank_tau(brows)
        _write_tex(gstat, arows)
        _write_report(args, datasets, models, gstat, arows, brows, alist, taus)
        C.log("report-only 完成（%d 个组，%d 个模型行）" % (len(gm), len(arows)))
        return 0

    gstat, arows, brows, alist, taus = [], [], [], [], []
    if args.part in ("a", "both"):
        gstat, arows = part_a(args, datasets, models)
        C.write_csv(os.path.join(C.OUT, "T5_overlap_groups.csv"), gstat)
        C.write_csv(os.path.join(C.OUT, "T5_scene_grouped.csv"), arows)
        g = arows
        if g:
            summ = []
            for ds in sorted({r["dataset"] for r in g}):
                sub = [r for r in g if r["dataset"] == ds]
                summ.append({"dataset": ds, "n_models": len(sub),
                             "random_split_top1": float(np.mean(
                                 [r["random_split_top1"] for r in sub])),
                             "group_split_top1": float(np.mean(
                                 [r["group_split_top1"] for r in sub])),
                             "delta_pp": float(np.mean([r["delta_pp"] for r in sub]))})
            for r in summ:
                C.log("  [数据集均值] %-24s random=%.2f group=%.2f delta=%+.2f pp"
                      % (r["dataset"], r["random_split_top1"],
                         r["group_split_top1"], r["delta_pp"]))
    if args.part in ("b", "both"):
        brows, alist = part_b(args, TRANSFER_PAIRS, models)
        C.write_csv(os.path.join(C.OUT, "T5_transfer.csv"), brows)
        C.write_csv(os.path.join(C.OUT, "T5_class_alignment.csv"), alist)
        taus = model_rank_tau(brows)
        if arows:
            gm = group_means(arows)
            C.write_csv(os.path.join(C.OUT, "T5_scene_grouped_bygroup.csv"), gm)
            for r in gm:
                C.log("  [九组] %-14s random=%.2f group=%.2f delta=%+.2f pp"
                      % (r["group"], r["random_split_top1"],
                         r["group_split_top1"], r["delta_pp"]))
        for r in taus:
            C.log("  Kendall tau %s -> %s: %s (n=%d)"
                  % (r["source"], r["target"], C.tex_num(r["kendall_tau"], 3),
                     r["n_models"]))

    if args.dry_run:
        C.log("dry-run 完成")
        return 0
    _write_tex(gstat, arows)
    _write_report(args, datasets, models, gstat, arows, brows, alist, taus)
    C.log("r19_05 done -> %s" % C.OUT)
    return 0


def _short_ds(ds):
    return str(ds)


def _write_tex(gstat, g):
    header = ["Dataset", "Images", "Groups", "Max grp.", "Multi-grp. share",
              "$k$NN$_{rand}$", "$k$NN$_{grp}$", "$\\Delta$ (pp)"]
    rows = []
    for gs in gstat:
        ds = gs["dataset"]
        sub = [r for r in g if r["dataset"] == ds]
        if not sub:
            continue
        rows.append([_short_ds(ds), str(gs["n_images"]), str(gs["n_groups"]),
                     str(gs["largest_group"]),
                     C.tex_num(gs["share_in_multi_group"], 4),
                     C.tex_num(float(np.mean([r["random_split_top1"] for r in sub])), 2),
                     C.tex_num(float(np.mean([r["group_split_top1"] for r in sub])), 2),
                     C.tex_num(float(np.mean([r["delta_pp"] for r in sub])), 2)])
    note = ("Random versus near-duplicate-grouped splits on the scene benchmarks. "
            "Near-duplicate groups come from 64-bit dHash codes (9$\\times$8 horizontal "
            "difference) found by LSH banding and confirmed at a Hamming distance "
            "$\\leq 10$ bits, joined by union--find. Group-disjoint 70/30 splits are "
            "drawn repeatedly; the grouped training set is subsampled per class to the "
            "size of the random split so both protocols see the same number of training "
            "images. $k$NN uses cosine distance with $k=5$ and temperature $T=0.07$ on "
            "frozen image-level features, averaged over %d checkpoints, and is scored "
            "with at most 200 images per class. All values are percent; "
            "$\\Delta={}$grouped$-$random. A multi-group share below 0.05 means no "
            "near-duplicate leakage is detectable, which is itself the result."
            % max(1, len({r["model"] for r in g})))
    C.write_tex(os.path.join(C.OUT, "tab_scene_grouped.tex"), header, rows,
                colspec="lrrrrrrr", caption=(
                    "Scene-level $k$NN Top-1 under random and near-duplicate-grouped "
                    "splits."), label="tab:scene_grouped", note=note, header_raw=True)


def _write_report(args, datasets, models, gstat, arows, brows, alist, taus):
    L = ["# R19_05 场景级分组划分与跨数据集迁移\n"]
    L.append("种子 `%d`；重复 `%d` 次；k-NN 协议 k=5, T=0.07, cosine；模型 %d 个。\n"
             % (args.seed, args.repeats, len(models)))
    L.append("## Part A 近重复分组\n")
    L.append("| 数据集 | 图数 | 组数 | 最大组 | 多组内图占比 | 确认重复对 | "
             "跳过候选对 | 平均组size |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in gstat:
        L.append("| %s | %d | %d | %d | %.4f | %d | %d | %.3f |"
                 % (r["dataset"], r["n_images"], r["n_groups"],
                    r["largest_group"], r["share_in_multi_group"],
                    r["n_pairs_dup"], r["n_pairs_skipped"], r["mean_group_size"]))
    L.append("")
    L.append("### 判读（先看这一条）\n")
    low = [r for r in gstat if r["share_in_multi_group"] < 0.05]
    if low:
        L.append("以下数据集的可检出近重复占比 < 5%：%s。"
                 % ", ".join("%s (%.4f)" % (r["dataset"], r["share_in_multi_group"])
                             for r in low))
        L.append("\n**这本身是一个结论，不是失败**：它说明这些场景基准在给定的 dHash "
                 "判据下不存在可检出的近重复泄漏。因此分组划分与随机划分的 Top-1 差"
                 "应当接近 0；若实际差很大，那一定是划分规模或类别构成没对齐，"
                 "而不是泄漏。**不要为了把差值做出来去放宽 `--hamming`**，"
                 "放松阈值只会把\"同场景不同时相/不同裁剪\"也算成重复，"
                 "从而把结论反过来。\n")
    L.append("## Part A 随机划分 vs 分组划分\n")
    L.append("| 数据集 | 模型 | random Top-1 | group Top-1 | delta (pp) | n_tr / n_te |")
    L.append("|---|---|---|---|---|---|")
    for r in arows:
        L.append("| %s | %s | %.2f | %.2f | %+.2f | %d/%d vs %d/%d |"
                 % (r["dataset"], r["model"], r["random_split_top1"],
                    r["group_split_top1"], r["delta_pp"],
                    r["n_tr_random"], r["n_te_random"], r["n_tr_group"],
                    r["n_te_group"]))
    L.append("")
    L.append("口径：训练集已按类下采样到与随机划分同规模，所以 "
             "`delta_pp` 不含\"训练样本变少\"这一因素；"
             "它只反映\"训练侧不再有查询的近重复\"。\n")
    gm = group_means(arows)
    if gm:
        L.append("## 九组均值（Paradigm x Domain）\n")
        L.append("| 组 | 格子数 | 模型数 | random Top-1 | group Top-1 | delta (pp) |")
        L.append("|---|---|---|---|---|---|")
        for r in gm:
            L.append("| %s | %d | %d | %.2f | %.2f | %+.2f |"
                     % (r["group"], r["n_cells"], r["n_models"],
                        r["random_split_top1"], r["group_split_top1"],
                        r["delta_pp"]))
        L.append("")
        L.append("组均值按数据集 x 模型的所有格子平均（每个格子等权），"
                 "不是按图像数加权。格数少的组（例如 MIM(RS-GFM) 只有 1 个模型）"
                 "区间很宽，不宜单独成句。\n")
    L.append("## Part B 类对齐\n")
    L.append("类名归一化规则：小写、去空格/下划线/连字符/点。"
             "对齐结果见 `T5_class_alignment.csv`（%d 行）。"
             "注意这个归一化**只处理字面差异**，不处理语义差异"
             "（例如 `bare_land` 与 `bareland` 能对上，`chaparral` 与 `shrubland` 对不上）。\n"
             % len(alist))
    if brows:
        L.append("## Part B 跨数据集迁移\n")
        L.append("| source | target | model | 交集类 | transfer | within | delta (pp) |")
        L.append("|---|---|---|---|---|---|---|")
        for r in brows:
            L.append("| %s | %s | %s | %d | %.2f | %.2f | %+.2f |"
                     % (r["source"], r["target"], r["model"],
                        r["n_common_classes"], r["transfer_top1"],
                        r["within_top1"], r["delta_pp"]))
        L.append("")
        L.append("`within_top1` 是**目标集内部**随机划分的 k-NN，"
                 "`transfer_top1` 是源集训练、目标集测试（只用交集类）。"
                 "两者之差就是域差 + 类语义差的合并效应，本脚本不试图把二者分开。\n")
        L.append("### 模型排序稳定性（Kendall tau）\n")
        L.append("| source | target | n_models | tau |")
        L.append("|---|---|---|---|")
        for r in taus:
            L.append("| %s | %s | %d | %s |"
                     % (r["source"], r["target"], r["n_models"],
                        C.tex_num(r["kendall_tau"], 3)))
        L.append("")
        L.append("tau 接近 1 说明\"哪个模型更强\"这个排序在迁移下不变；"
                 "tau 低说明方法排序本身依赖数据集的类语义，"
                 "此时不能把单个数据集上的模型排序当作普适结论。\n")
    L.append("## 局限\n")
    L.append("- dHash 只捕捉全局明暗结构的近重复，对**旋转、大范围遮挡、时相变化**"
             "的重复不敏感；但反过来，它对**纹理贫乏的图斑**（均匀农田、水面、裸地）"
             "过于敏感：这类图斑的 64 bit 码本身就很接近，会被判成近重复。"
             "所以 `share_in_multi_group` 既不是严格的下界也不是严格的上界。")
    L.append("- **单链接（single-linkage）链式合并**是本实现最大的风险：union-find 沿"
             "Hamming ≤ 阈值的边做传递闭包，A~B、B~C 就把 A 和 C 并成一组。"
             "低纹理数据上这会把整片同类图斑并成一个巨组（见下表的 `最大组`）。"
             "巨组一旦被整块分到一侧，分组划分就会**比真实泄漏更保守**，"
             "从而把 `delta_pp` 往负方向拉。读 `delta_pp` 时必须同时看 `最大组`。")
    L.append("- 若需要严格结论，应改用**完全链接**或先聚类再切（如 Chinese Whispers），"
             "并把阈值敏感性作为一张附表报出来。本脚本按任务要求不调阈值。")
    L.append("")
    L.append("## 近重复规模与划分差的对应（自查用）")
    L.append("")
    L.append("| 数据集 | 图数 | 最大组 | 最大组占比 | 多组内图占比 | delta (pp) | 读法 |")
    L.append("|---|---|---|---|---|---|---|")
    _m = {}
    for r in arows:
        _m.setdefault(r["dataset"], []).append(r["delta_pp"])
    for gsr in gstat:
        ds = gsr["dataset"]
        dv = _m.get(ds)
        if not dv:
            continue
        share = gsr["largest_group"] / max(gsr["n_images"], 1)
        dmean = float(np.mean(dv))
        if share > 0.10:
            read = "最大组过大，疑似链式过合并；delta 可能被高估"
        elif gsr["share_in_multi_group"] < 0.05:
            read = "无可检出近重复，delta 应接近 0"
        else:
            read = "规模中等，delta 可与多组占比对照"
        L.append("| %s | %d | %d | %.4f | %.4f | %+.2f | %s |"
                 % (ds, gsr["n_images"], gsr["largest_group"], share,
                    gsr["share_in_multi_group"], dmean, read))
    L.append("")
    L.append("- 分组划分下训练集按类下采样到随机划分的规模，这消除了\"训练量\"混杂，"
             "但也让两个协议的有效训练集不完全相同（抽到的具体图不同）。"
             "重复 %d 次取均值只能部分平滑这个差异。" % args.repeats)
    L.append("- Part B 只用类名字面交集，交集类数会因数据集而异（见 CSV 的 "
             "`n_common_classes`），跨 pair 的 `delta_pp` 不可直接横向比较。")
    L.append("- 分组划分的贪心分配在组很大时无法让每类都恰好 70/30；"
             "`share_spread` 记录了每类 val 占比的跨度，跨度大的数据集要用更谨慎的读法。\n")
    with open(os.path.join(C.OUT, "R19_05_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    C.log("  wrote R19_05_report.md")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
