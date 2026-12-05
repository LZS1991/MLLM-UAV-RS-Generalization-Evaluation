#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r03_frechet_unified.py：把「跨数据集共享标准化」的 Fréchet 做成主方案

★ 关键口径（v2）
----------------
v1 想把「六个数据集 + 全部 32 个模型」池化成一套标准化参数，这是**错的**：
不同骨干的输出维度不同（512 / 768 / 1024 / 1536 / 2048），
共享的 mean/std 向量在维数上就不成立，实测报
`operands could not be broadcast together with shapes (1024,) (768,)`。

正确的共享范围是**同一模型内部的六个数据集**：Fréchet 比较的本来就是
「同一个骨干在不同数据集上的特征分布」，标准化参数必须按模型各自估计。
两套方案因此定义为：

    pair      该数据集对的两份特征池化后估计 (m, s)   ← 现行主分析
    unified   该模型的六个数据集池化后估计 (m, s)     ← 本脚本建议的主方案

实现
----
每个 (model, dataset) 只算一次**原始矩** (μ, Σ, n)，两套标准化都由它解析推得：

    z = (x - m)/s  ⇒  E[z] = (μ - m)/s ,  Cov(z) = Σ ⊘ (s ⊗ s)

阈值（主文 Sec. IV-A 固定值，非分位数）
    R̄₃ = 0.28 ；d² = 670
稳健性另扫 5×5 = 25 组：R̄₃ ∈ {0.25,0.28,0.30,0.35,0.40}，
                        d² ∈ {400,500,750,1000,1500}

用法
    python 02_metric_recompute/r03_frechet_unified.py
    python 02_metric_recompute/r03_frechet_unified.py --cap 20000     # 每数据集抽样提速

输出
    R03_frechet_pairs.csv      每模型 15 对的两种距离
    R03_frechet_model.csv      每模型两种均值 + 四象限 + 阈值稳健性
    R03_quadrant_changes.csv   unified 与 pair 的象限差异清单
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402

R3_CUT = 0.28
D_CUT = 670.0
R3_GRID = [0.25, 0.28, 0.30, 0.35, 0.40]
D_GRID = [400.0, 500.0, 750.0, 1000.0, 1500.0]
PAIRS = list(itertools.combinations(range(6), 2))


def src_of(model):
    """受影响模型读重抽特征，其余读归档。

    ★ v1 重写时漏了这一步，导致 3 个模型的 R3 / Fréchet 全是旧值
      （实测 MTP-L 报 0.581 而新值是 0.283，GFM 报 2087.2 与正文一致）。
    """
    return "repaired" if model in C.FIXED else "archive"


def raw_moments(model, dataset, cap=0):
    """原始 μ、Σ 与样本数。cap>0 时按固定种子抽样。"""
    X = C.feat(model, dataset, src_of(model))
    if cap and len(X) > cap:
        X = X[np.random.default_rng(0).choice(len(X), cap, replace=False)]
    X = X.astype(np.float64)
    n = len(X)
    mu = X.mean(0)
    Xc = X - mu
    cov = (Xc.T @ Xc) / max(n - 1, 1)
    return mu, cov, n


def pooled_moments(mus, covs, ns):
    """把同一模型多个数据集的原始矩池化成 (m, s)。"""
    tot = float(sum(ns))
    m = sum(n * mu for n, mu in zip(ns, mus)) / tot
    second = sum(n * (cov.diagonal() + mu ** 2)
                 for n, mu, cov in zip(ns, mus, covs)) / tot
    s = np.sqrt(np.maximum(second - m ** 2, 1e-12))
    return m, s


def std_moments(mu, cov, m, s):
    return (mu - m) / s, cov / np.outer(s, s)


def frechet_from_moments(ma, Sa, mb, Sb):
    Ra = C._sqrtm_psd(Sa)
    M = Ra @ Sb @ Ra
    w = np.linalg.eigvalsh((M + M.T) / 2)
    tr = float(np.sqrt(np.clip(w, 0, None)).sum())
    return float(((ma - mb) ** 2).sum()) + float(
        np.trace(Sa) + np.trace(Sb) - 2 * tr)


def cell(r3, d, r3_cut=R3_CUT, d_cut=D_CUT):
    hi_r3, hi_d = r3 > r3_cut, d > d_cut
    if not hi_r3 and not hi_d:
        return "benign alignment"
    if hi_r3 and not hi_d:
        return "masked concentration"
    if hi_r3 and hi_d:
        return "active concentration"
    return "normal cross-dataset shift"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=0,
                    help="每数据集最多取多少行；0=全量（与主文一致）")
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()

    C.preflight()
    C.info()
    models = args.models or C.load_model_list()
    print(f"模型 {len(models)}   抽样上限 {args.cap or '全量'}")
    print("标准化范围：同一模型的六个数据集共享一套 (m, s)")
    print(f"逐模型计算（每个 {len(PAIRS)} 对数据集，pair/unified 两种）…")
    C.reset_prog()

    rows, mrows, skipped = [], [], []
    for mi, model in enumerate(models, 1):
        mus, covs, ns = [], [], []
        missing = False
        for ds in C.DATASETS:
            try:
                mu, cov, n = raw_moments(model, ds, args.cap)
            except FileNotFoundError:
                print(f"      {model} | {ds}  MISSING")
                missing = True
                break
            mus.append(mu)
            covs.append(cov)
            ns.append(n)
        if missing:
            C.prog(mi, len(models), model, "SKIP")
            skipped.append(model)
            continue

        m_u, s_u = pooled_moments(mus, covs, ns)       # 该模型跨六数据集的共享参数
        d_pair, d_uni = [], []
        for i, j in PAIRS:
            w = ns[i] / (ns[i] + ns[j])
            m_p = w * mus[i] + (1 - w) * mus[j]
            s_p = np.sqrt(np.maximum(
                w * (covs[i].diagonal() + mus[i] ** 2)
                + (1 - w) * (covs[j].diagonal() + mus[j] ** 2) - m_p ** 2, 1e-12))
            za, Sa = std_moments(mus[i], covs[i], m_p, s_p)
            zb, Sb = std_moments(mus[j], covs[j], m_p, s_p)
            dp = frechet_from_moments(za, Sa, zb, Sb)
            ua, Ua = std_moments(mus[i], covs[i], m_u, s_u)
            ub, Ub = std_moments(mus[j], covs[j], m_u, s_u)
            du = frechet_from_moments(ua, Ua, ub, Ub)
            d_pair.append(dp)
            d_uni.append(du)
            rows.append(dict(model=model, pair=f"{C.DATASETS[i]}|{C.DATASETS[j]}",
                             frechet_pair=dp, frechet_unified=du))

        r1s, r3s, hvs = [], [], []
        for ds in C.DATASETS:
            a, b, c = C.pca_metrics(C.feat(model, ds, src_of(model)))
            r1s.append(a); r3s.append(b); hvs.append(c)
        r3m = float(np.mean(r3s))
        mp, mu_ = float(np.mean(d_pair)), float(np.mean(d_uni))
        cells_p = [cell(r3m, mp, rc, dc)
                   for rc, dc in itertools.product(R3_GRID, D_GRID)]
        cells_u = [cell(r3m, mu_, rc, dc)
                   for rc, dc in itertools.product(R3_GRID, D_GRID)]
        mrows.append(dict(
            model=model, R1=float(np.mean(r1s)), R3=r3m, H_var=float(np.mean(hvs)),
            frechet_pair=mp, frechet_unified=mu_,
            d_feat=int(len(mus[0])), n_pair=len(PAIRS),
            cell_pair=cell(r3m, mp), cell_unified=cell(r3m, mu_),
            stable_pair=int(len(set(cells_p)) == 1),
            stable_unified=int(len(set(cells_u)) == 1),
            cells_pair="/".join(sorted(set(cells_p))),
            cells_unified="/".join(sorted(set(cells_u))),
        ))
        C.prog(mi, len(models), model,
               f"d2 pair={mp:8.1f} uni={mu_:8.1f} "
               f"{mrows[-1]['cell_pair'][:10]}->{mrows[-1]['cell_unified'][:10]}")

    if skipped:
        print(f"\n[WARN] 跳过 {len(skipped)} 个模型（缺特征文件）：{skipped[:5]}")

    C.write_csv(rows, "R03_frechet_pairs.csv", ["model", "pair"])
    C.write_csv(mrows, "R03_frechet_model.csv", ["model"])

    ch = [r for r in mrows if r["cell_pair"] != r["cell_unified"]]
    C.write_csv(ch, "R03_quadrant_changes.csv", ["model"])
    print(f"\n象限发生变化的模型：{len(ch)} / {len(mrows)}")
    for r in ch:
        print(f"  {r['model']:32s} {r['cell_pair']:26s} -> {r['cell_unified']}")
    print("\n注意：变更后需按新主方案重画 Fig. 5 并重填 tab:diag_anchors。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
