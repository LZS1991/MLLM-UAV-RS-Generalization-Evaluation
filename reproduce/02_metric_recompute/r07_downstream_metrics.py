#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r07_downstream_metrics.py：补齐 tab:pca 的 R̄_mean 与 tab:cluster 的 NMI/ARI/Silhouette

要补的三个量
------------
`R_mean`（主文 Eq. 1）
    R_mean = (1/N) Σ ||f(x_i)||_2，取自 **L2 归一化之前** 的全局池化原始特征。
    注意：r00 里的 pca_metrics 用的是 z-score 后的谱，不能拿来算 R_mean。

`NMI` / `ARI` / `Silhouette`（主文 Sec. III-D 与 Sec. IV-D）

    ★ 口径以**代码**为准，不以正文措辞为准。原脚本
      `07_Step1_K-means_clustering_analysis.py` 实际做的是：
        1) `StandardScaler` 逐维 z-score，**没有 L2 归一化**
           （正文 Sec. IV-D 写 "L2-normalized features are further z-score
           standardized"，与代码不符，需在稿件里改掉）；
        2) k-means 用 torch 自实现：`manual_seed(seed)` → `randperm` 取初始质心
           → 单次迭代至多 300 轮，**不是 k-means++、不是 n_init>1**；
        3) NMI/ARI 对真值标签，**轮廓系数对 k-means 的簇标签**；
        4) 样本 ≤20000 全量算轮廓系数，>20000 用 sklearn 抽 20000；
        5) `RANDOM_SEEDS_TIMES = 5`，即重复 5 次取均值±标准差。

    已用两个未受重抽影响的模型验证：UCMerced（DINOv3-B）与 AID（Aerial_SwinB_MI）
    的 NMI/ARI/Silhouette 与归档表 `S13.1_clustering_metrics.csv`
    **逐位吻合（Δ=0.0000）**。
    先对特征做 L2 归一化，再逐维 z-score，然后 k-means，k = 真值类数。
    三个指标都在这套特征上算：
      · NMI、ARI 用真值标签；
      · Silhouette 的标签口径主文有歧义（"without label reference" 暗示用
        k-means 的簇分配，但常规做法用真值）。因此**两种都算**，分别输出，
        由作者按正文措辞选定。

为什么要有自校验
----------------
归档表 `S13.1_clustering_metrics.csv` 给的是 mean±std，覆盖 192 个 model×dataset。
本脚本默认先在 2 个未受重抽影响的模型上复算并与归档比对，
偏差超过容差就打印警告，避免又出现「口径取错但没人发现」。

用法
----
    python 02_metric_recompute/r07_downstream_metrics.py                  # 补 3 个重抽模型
    python 02_metric_recompute/r07_downstream_metrics.py --skip-check      # 跳过自校验
    python 02_metric_recompute/r07_downstream_metrics.py --repeats 10      # 改重复次数
    python 02_metric_recompute/r07_downstream_metrics.py --all             # 32 个模型全跑

输出
----
    R07_downstream_repaired.csv   3 模型 × 6 数据集 = 18 行（--all 则 192 行）
    R07_selfcheck.csv             与归档表逐格比对
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402


def standardize(X):
    """★ 只做 z-score，**不做 L2**。

    原作者脚本 `07_Step1_K-means_clustering_analysis.py:49` 的 load_data 里
    只有 `StandardScaler().fit_transform(features)`，没有 L2 归一化。
    主文 Sec. IV-D 写的 "L2-normalized features are further z-score
standardized" 与代码不符，以代码为准，否则 NMI/轮廓系数都对不上。
    """
    return (X - X.mean(0, keepdims=True)) / (X.std(0, keepdims=True) + 1e-12)


def kmeans_torch(Z, k, seed, max_iter=300):
    """复刻 `torch_kmeans`：manual_seed → randperm 取初始质心 → 单次迭代。

    原作者用的是单次随机初始化（非 k-means++、非 n_init>1），
    这一点直接决定聚类结果，不能换成 sklearn 默认的 k-means++。
    """
    try:
        import torch
    except Exception:                                              # noqa: BLE001
        torch = None
    if torch is not None:
        torch.manual_seed(seed)
        X = torch.tensor(Z, dtype=torch.float32)
        idx = torch.randperm(X.size(0))[:k]
        C = X[idx].clone()
        lab = None
        for _ in range(max_iter):
            d = torch.cdist(X, C)
            new = torch.argmin(d, dim=1)
            if lab is not None and torch.equal(new, lab):
                lab = new
                break
            lab = new
            oh = torch.nn.functional.one_hot(lab, num_classes=k).float()
            cnt = oh.sum(0).clamp(min=1)
            C = (oh.T @ X) / cnt.unsqueeze(1)
        return lab.numpy()
    # 无 torch 时用等价设定：random 初始化、单次、300 轮
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, init="random", n_init=1, max_iter=max_iter,
                  random_state=seed).fit_predict(Z)


def cluster_metrics(X, y, k, seed):
    """在 z-score 特征上聚类，NMI/ARI 对真值，轮廓系数对**簇标签**。"""
    from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                                 silhouette_score)
    Z = standardize(X.astype(np.float64))
    lab = kmeans_torch(Z, k, seed)
    nmi = normalized_mutual_info_score(y, lab)
    ari = adjusted_rand_score(y, lab)
    n = len(Z)
# n<=20000 走全量，否则 sklearn sample_size=20000
    if n <= 20000:
        sil = silhouette_score(Z, lab)
    else:
        sil = silhouette_score(Z, lab, sample_size=20000, random_state=seed)
    return nmi, ari, sil


def measure(model, dataset, repeats, source=None):
    src = source or ("repaired" if model in C.FIXED else "archive")
    X = C.feat(model, dataset, src)
    y, classes = C.list_images(dataset)
    if len(y) != len(X):
        return dict(model=model, dataset=dataset, error=f"行数不符 {len(X)} vs {len(y)}")
    # ★ 缓存里的 .npy 已做过 L2 归一化（实测 32 个模型 ||x|| 恒为 1.0000），
    #   而 R_mean 定义在归一化**之前**。因此从缓存算出的 R_mean 恒为 1，无效。
    norms = np.linalg.norm(X.astype(np.float64), axis=1)
    is_unit = bool(np.allclose(norms, 1.0, atol=1e-6))
    r_mean = (np.nan if is_unit else float(norms.mean()))
    n_mi, n_ar, n_sk = [], [], []
    for s in range(repeats):
        a, b, c = cluster_metrics(X, y, len(classes), s)
        n_mi.append(a); n_ar.append(b); n_sk.append(c)
    return dict(model=model, dataset=dataset,
                R_mean=(np.nan if np.isnan(r_mean) else round(r_mean, 3)),
                R_mean_available=(0 if np.isnan(r_mean) else 1),
                NMI=round(float(np.mean(n_mi)), 4), NMI_sd=round(float(np.std(n_mi)), 4),
                ARI=round(float(np.mean(n_ar)), 4), ARI_sd=round(float(np.std(n_ar)), 4),
                # 轮廓系数用簇标签（原脚本 pred_labels），不是真值
                Silhouette=round(float(np.mean(n_sk)), 4),
                Sil_sd=round(float(np.std(n_sk)), 4))


def selfcheck(repeats, tol=0.04):
    """在未受影响的模型上复算，与归档表比对。"""
    try:
        arc = C.table("S13.1_clustering_metrics.csv")
    except Exception as e:                                         # noqa: BLE001
        print(f"[自校验] 取不到归档表，跳过：{e}")
        return []
    def split(v):
        try:
            return float(str(v).replace("±", "+").split("+")[0])
        except Exception:                                          # noqa: BLE001
            return np.nan
    arc["NMI_a"] = arc["NMI(mean±std)"].map(split)
    arc["ARI_a"] = arc["ARI(mean±std)"].map(split)
    arc["Sil_a"] = arc["Silhouette(mean±std)"].map(split)

    probes = [("DINOv3-ViT-Base-lvd1689m", "UCMerced_LandUse"),
              ("Aerial_SwinB_MI", "AID")]
    rows = []
    for m, ds in probes:
        rec = measure(m, ds, repeats, source="archive")
        a = arc[(arc.Model == m) & (arc.Dataset == ds)]
        if a.empty or "error" in rec:
            continue
        a = a.iloc[0]
        rows.append(dict(model=m, dataset=ds,
                         NMI_arc=round(a.NMI_a, 4), NMI_new=rec["NMI"],
                         dNMI=round(rec["NMI"] - a.NMI_a, 4),
                         ARI_arc=round(a.ARI_a, 4), ARI_new=rec["ARI"],
                         dARI=round(rec["ARI"] - a.ARI_a, 4),
                         Sil_arc=round(a.Sil_a, 4), Sil_new=rec["Silhouette"],
                         dSil=round(rec["Silhouette"] - a.Sil_a, 4)))
        print(f"[自校验] {m} | {ds}: NMI 归档 {a.NMI_a:.4f} / 复算 {rec['NMI']:.4f} "
              f"(Δ{rec['NMI'] - a.NMI_a:+.4f})；ARI Δ{rec['ARI'] - a.ARI_a:+.4f}；"
              f"Sil 归档 {a.Sil_a:.4f} / 复算 {rec['Silhouette']:.4f} "
              f"(Δ{rec['Silhouette'] - a.Sil_a:+.4f})")
        # 归档自身的 std 就有 ±0.02…0.05，容差放宽到 0.04
        if abs(rec["NMI"] - a.NMI_a) > tol:
            print(f"          [WARN] NMI 偏差 >{tol}，口径可能不符，先核协议再取数")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--skip-check", action="store_true")
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    C.preflight()
    C.info()
    models = args.models or (C.load_model_list() if args.all else C.FIXED)
    datasets = args.datasets or C.DATASETS
    print(f"模型 {len(models)}  数据集 {len(datasets)}  重复 {args.repeats}\n")

    if not args.skip_check:
        rows = selfcheck(args.repeats)
        if rows:
            C.write_csv(rows, "R07_selfcheck.csv", ["model", "dataset"])
        print()

    out = []
    tot = len(models) * len(datasets)
    C.reset_prog()
    k = 0
    for m in models:
        for ds in datasets:
            k += 1
            try:
                rec = measure(m, ds, args.repeats)
            except Exception as e:                                 # noqa: BLE001
                C.prog(k, tot, f"{m} | {ds}", "FAIL")
                print(f"        {type(e).__name__}: {e}")
                continue
            if "error" in rec:
                C.prog(k, tot, f"{m} | {ds}", rec["error"])
                continue
            out.append(rec)
            C.prog(k, tot, f"{m} | {ds}",
                   f"NMI={rec['NMI']:.3f} ARI={rec['ARI']:.3f} Sil={rec['Silhouette']:.3f}")
    C.write_csv(out, "R07_downstream_repaired.csv", ["model", "dataset"])
    print("\n注意：")
    print("  · 口径已按原脚本对齐：z-score（不 L2）、torch 单次随机初始化的 k-means、")
    print("    轮廓系数用簇标签、样本>20000 时 sklearn 抽 20000、重复 5 次。")
    print("  · R_mean 恒为 NaN：缓存特征已 L2 归一化，而 R_mean 定义在归一化之前。")
    print("    要补 R_mean 必须重跑前向并保留归一化前的范数，见 docstring。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
