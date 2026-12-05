#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r10_frechet_decomp.py：补 S10a 表，d² 的均值项 / 协方差项分解

背景
----
SM 的 Table S10a 逐模型给出 d² 的分解：

    Total = Mean term + Covariance term
    Mean share = Mean term / Total
    Per dimension = Total / d_feat

重抽后这三个模型的 Total 变了（GFM 2087.2→278.0 等），但分解项没有现成结果。
本脚本按 r03 的**逐对标准化**口径重算这三项，保证与主表 Total 同源。

口径
----
对每个数据集对 (a,b)：
    Za, Zb = 在该对的池化样本上标准化（与 r03 的 pair 方案一致）
    Mean term = ||E[Za] - E[Zb]||²
    Cov  term = Tr(Sa + Sb - 2 (Sa Sb)^{1/2})
两者对 15 对取算术平均，再求和得 Total。

用法
    python 02_metric_recompute/r10_frechet_decomp.py

输出
    R10_frechet_decomp.csv  Model, d_feat, Mean_term, Cov_term, Mean_share, Total, Per_dim
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402
from r03_frechet_unified import (PAIRS, raw_moments,               # noqa: E402
                                 std_moments)

DATASETS = C.DATASETS


def decompose(model, cap=0):
    mus, covs, ns = {}, {}, {}
    for ds in DATASETS:
        mus[ds], covs[ds], ns[ds] = raw_moments(model, ds, cap)
    mean_t, cov_t = [], []
    for i, j in PAIRS:
        a, b = DATASETS[i], DATASETS[j]
        w = ns[a] / (ns[a] + ns[b])
        m_p = w * mus[a] + (1 - w) * mus[b]
        s_p = np.sqrt(np.maximum(
            w * (covs[a].diagonal() + mus[a] ** 2)
            + (1 - w) * (covs[b].diagonal() + mus[b] ** 2) - m_p ** 2, 1e-12))
        za, Sa = std_moments(mus[a], covs[a], m_p, s_p)
        zb, Sb = std_moments(mus[b], covs[b], m_p, s_p)
        mean_t.append(float(((za - zb) ** 2).sum()))
        Ra = C._sqrtm_psd(Sa)
        M = Ra @ Sb @ Ra
        w2 = np.linalg.eigvalsh((M + M.T) / 2)
        tr = float(np.sqrt(np.clip(w2, 0, None)).sum())
        cov_t.append(float(np.trace(Sa) + np.trace(Sb) - 2 * tr))
    mt, ct = float(np.mean(mean_t)), float(np.mean(cov_t))
    tot = mt + ct
    return dict(model=model, d_feat=int(len(mus[DATASETS[0]])),
                Mean_term=round(mt, 1), Cov_term=round(ct, 1),
                Mean_share=round(mt / tot, 2), Total=round(tot, 1),
                Per_dim=round(tot / len(mus[DATASETS[0]]), 2))


def main():
    C.preflight()
    C.info()
    rows, tot, k = [], len(C.FIXED), 0
    C.reset_prog()
    for m in C.FIXED:
        k += 1
        try:
            r = decompose(m)
            rows.append(r)
            C.prog(k, tot, m, f"Total={r['Total']:.1f}")
        except Exception as e:                                     # noqa: BLE001
            C.prog(k, tot, m, "FAIL")
            print(f"        {type(e).__name__}: {e}")
    C.write_csv(rows, "R10_frechet_decomp.csv", ["model"])
    print("\n与 S10a 对照：Total 应等于 R03 的 frechet_pair（逐对标准化口径）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
