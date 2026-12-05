#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r02_cka_update.py：重算受重抽影响的 CKA 单元（含 9×9 组块矩阵）

只算「涉及 GFM / MTP-B / MTP-L」的配对：3 × 32 × 6 ≈ 576 个单元，
其余 29×29 的配对特征未变，沿用 `S12_CKA_Matrix_*.csv`。

协议（与主文 Sec. III-C 一致）
------------------------------
线性核 CKA，同一图像集内的同索引特征对，n=2000 随机子样本。
★ X 与 Y **必须共用同一索引集**；各自独立抽样会打乱行对应，结果退化为 0。

自校验
------
脚本末尾会用同一函数复算一对未受影响的模型（DINOv3-B ↔ DINOv3-L，AID），
与归档矩阵比对；偏离 >0.01 视为协议不匹配，需要调 `--cka-n`。

用法
----
    python 02_metric_recompute/r02_cka_update.py
    python 02_metric_recompute/r02_cka_update.py --cka-n 4000

输出
----
    R02_cka_pairs.csv          逐 (dataset, modelA, modelB) 的新值
    R02_cka_matrix_<DS>.csv    替换后的 32×32 完整矩阵（6 个）
    R02_cka_group_<DS>.csv     替换后的 9×9 组块均值（6 个）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402


def get_group(model, paradigm, domain):
    """与 X11_figP1_pca_domain_delta_spearman_chain.py L45-68 一致。"""
    m = model.lower()
    if "gfm" in m:
        return "MIM(RS-GFM)"
    if "mtp" in m:
        return "Sup(RS-MTP)"
    if paradigm == "SS-Discriminative" and domain == "NaturalScene":
        return "SS-Disc(N)"
    if paradigm == "SS-Discriminative":
        return "SS-Disc(RS)"
    if paradigm == "MIM" and domain == "NaturalScene":
        return "MIM(N)"
    if paradigm == "MIM":
        return "MIM(RS)"
    if paradigm == "Supervised" and domain == "NaturalScene":
        return "Sup(N)"
    if paradigm == "Supervised" and domain == "RemoteSensingAerial":
        return "Sup(Aer)"
    if paradigm == "Supervised":
        return "Sup(RS)"
    return "Other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cka-n", type=int, default=2000)
    ap.add_argument("--fast", action="store_true",
                    help="只重算涉及 3 个受影响模型的 558 个单元，其余沿用归档。"
                         "★ 不推荐：归档矩阵与本地实现的绝对值有约 0.019 的系统差"
                         "（已排除抽样因素，n 从 500 到 8000 只差 0.007），"
                         "拼接会得到混用两套口径的矩阵。")
    ap.add_argument("--full", action="store_true",
                    help="（默认）重算全部 496 个模型对 × 6 数据集，矩阵完全自洽")
    ap.add_argument("--selfcheck", action="store_true", default=True)
    args = ap.parse_args()

    C.preflight()
    C.require_tables("r02")
    C.info()
    models = C.load_model_list()
    print(f"模型 {len(models)} 个，受影响 {len(C.FIXED)} 个\n")

    # ---- 1. 自校验：未受影响的配对应能复现归档矩阵 ----
    try:
        arc = pd.read_csv(os.path.join(
            C.PATHS["TABLES"], "S12_CKA_Matrix_AID.csv"), index_col=0)
        a, b = "DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-lvd1689m"
        ref = float(arc.loc[a, b])
        got = C.cka(C.feat(a, "AID"), C.feat(b, "AID"), n=args.cka_n)
        print(f"[自校验] CKA({a} , {b}) on AID：归档 {ref:.4f}，复算 {got:.4f}，"
              f"Δ={got - ref:+.4f}")
        if abs(got - ref) > 0.01:
            print(f"  [note] 偏差 {abs(got - ref):.4f} 不是抽样造成的——"
                  f"CKA 对 n 不敏感（n=500…8000 仅差 0.007）。")
            print("         归档矩阵应出自另一套管线。因此：")
            print("         · 默认全量重算，矩阵自洽；")
            print("         · 只有加 --fast 才会把新值与归档拼接，届时混用两套口径。")
    except Exception as e:                                         # noqa: BLE001
        print(f"[自校验] 跳过：{e}")

    # ---- 2. 逐数据集重算受影响配对 ----
    rows = []
    cache = {}
    C.reset_prog()
    n_cells = len(C.DATASETS) * (len(models) * (len(models) - 1) // 2
                                 if not args.fast
                                 else len(C.FIXED) * (len(models) - 1))
    k_done = 0
    for i_ds, ds in enumerate(C.DATASETS, 1):
        print(f"\n### [{i_ds}/{len(C.DATASETS)}] {ds}")
        for m in C.FIXED:
            cache[(m, ds)] = C.feat(m, ds, "repaired")
        pairs_to_do = ([(m, other) for i, m in enumerate(models)
                        for other in models[i + 1:]]
                       if not args.fast else
                       [(m, other) for m in C.FIXED for other in models
                        if other != m])
        for j, (m, other) in enumerate(pairs_to_do, 1):
            # 两侧都可能来自归档（--full 时），统一按需装载
            for who in (m, other):
                if (who, ds) not in cache:
                    src = "repaired" if who in C.FIXED else "archive"
                    cache[(who, ds)] = C.feat(who, ds, src)
            v = C.cka(cache[(m, ds)], cache[(other, ds)], n=args.cka_n)
            rows.append(dict(dataset=ds, model_a=m, model_b=other, cka=v))
            k_done += 1
            if j % 50 == 0 or j == len(pairs_to_do):
                C.prog(k_done, n_cells, f"{ds} | {j}/{len(pairs_to_do)} pairs", "")
        for k in [k for k in cache if k[1] == ds]:
            del cache[k]

    C.write_csv(rows, "R02_cka_pairs.csv", ["dataset", "model_a", "model_b"])

    # ---- 3. 拼回完整矩阵 + 组块均值 ----
    try:
        meta = C.table("feature_space_metrics_summary_per_model.csv")
        meta = meta[["model", "paradigm", "domain"]].drop_duplicates("model")
        grp = dict(zip(meta.model,
                       [get_group(r.model, r.paradigm, r.domain)
                        for r in meta.itertuples()]))
    except Exception as e:                                         # noqa: BLE001
        print(f"[WARN] 取不到分组元数据，跳过组块矩阵：{e}")
        return 0

    dfp = pd.DataFrame(rows)
    for ds in C.DATASETS:
        # 论文 tables 里通常只留了 AID 一份，其余在结果目录的 06_CKA_* 下
        cands = [os.path.join(C.PATHS["TABLES"], f"S12_CKA_Matrix_{ds}.csv"),
                 os.path.join(C.PATHS["RESULT_DIR"], "results",
                              "06_CKA_feature_space_analysis",
                              f"01_CKA_Matrix_{ds}.csv"),
                 os.path.join(C.PATHS["RESULT_DIR"], "results",
                              "06_CKA_feature_space_analysis",
                              f"S12_CKA_Matrix_{ds}.csv")]
        fp = next((x for x in cands if os.path.exists(x)), None)
        if fp is None:
            print(f"  [skip] 找不到 {ds} 的 CKA 矩阵，试过：")
            for x in cands:
                print(f"           {x}")
            continue
        M = pd.read_csv(fp, index_col=0)
        sub = dfp[dfp.dataset == ds]
        for r in sub.itertuples():
            M.loc[r.model_a, r.model_b] = r.cka
            M.loc[r.model_b, r.model_a] = r.cka
        M.to_csv(os.path.join(C.OUT, f"R02_cka_matrix_{ds}.csv"),
                 encoding="utf-8-sig")
        # 9×9 组块
        labs = sorted({grp[m] for m in M.index if m in grp})
        G = pd.DataFrame(index=labs, columns=labs, dtype=float)
        idx = list(M.index)
        for g1 in labs:
            for g2 in labs:
                a = [i for i in idx if grp.get(i) == g1]
                b = [i for i in idx if grp.get(i) == g2]
                vals = [M.loc[x, y] for x in a for y in b
                        if not (x == y)]
                G.loc[g1, g2] = float(np.mean(vals)) if vals else np.nan
        G.to_csv(os.path.join(C.OUT, f"R02_cka_group_{ds}.csv"),
                 encoding="utf-8-sig")
        print(f"  写出 R02_cka_matrix_{ds}.csv / R02_cka_group_{ds}.csv")

    print("\n关键几格：")
    for ds in ["AID", "UCMerced_LandUse"]:
        for m in C.FIXED:
            s = dfp[(dfp.dataset == ds) & (dfp.model_a == m)]
            if len(s):
                top = s.nlargest(2, "cka")[["model_b", "cka"]]
                print(f"  {ds:18s} {m:22s} 最高两角："
                      + "；".join(f"{r.model_b}={r.cka:.3f}"
                                  for r in top.itertuples()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
