#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r05_path_a.py：把 Path-a 的四项指标改成主文规定的四项（含 d²_Fréchet，去 R_mean）

要修的不一致
------------
主文 Sec. IV-E：关联分析用**四个**指标 `R1, R3, H_var, d²_Fréchet`，
且明确 `R_mean` 被排除、只作尺度描述符。
但 SM 表 S31a 的四个指标是 `r1, R3, H_var, R_mean`（含 R_mean、缺 Fréchet），
并给出 MIM→R_mean 的 a=−2.144、p=0.066 作为「最接近阈值」的那条。

本脚本按主文口径重算 2 个范式 × 4 个指标 = 8 条 Path-a，
CR1 三明治标准误、按预训练家族聚类、p 取 t 分布（n−k）。

方法（与 SM S31 自述一致）
--------------------------
以 Supervised 为参照，Y_M ~ 1 + SS-Disc + MIM，OLS 估计系数；
CR1 方差 = (X'X)⁻¹ [Σ_g X_g' e_g e_g' X_g] (X'X)⁻¹ × G/(G−1)·(n−1)/(n−k)

用法
----
    python 02_metric_recompute/r05_path_a.py
    python 02_metric_recompute/r05_path_a.py --include-rmean    # 同时给旧口径，便于对照

输出
----
    R05_path_a.csv        8 条（或 10 条含 R_mean）系数、SE、t、p、自由度
    R05_path_a_note.txt   与 S31a 的差异摘要
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402
from r04_icc_typeii import family_of                                # noqa: E402


def cr1_ols(X, y, groups):
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    meat = np.zeros((k, k))
    for g in np.unique(groups):
        m = groups == g
        Xg, eg = X[m], e[m]
        s = Xg.T @ eg
        meat += np.outer(s, s)
    G = len(np.unique(groups))
    corr = G / (G - 1) * (n - 1) / (n - k)
    V = XtX_inv @ meat @ XtX_inv * corr
    return beta, np.sqrt(np.diag(V)), G, n, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-rmean", action="store_true")
    args = ap.parse_args()

    C.preflight()
    C.require_tables("r05")
    C.info()
    merged = C.table("S31_mediation_merged_data.csv")
    print(f"输入 {merged.shape}  列：{list(merged.columns)[:10]}")

    # ★ 归档表里 GFM/MTP 的 r1/R3/H_var 是坏特征时代的旧值，必须替换成重抽后的值。
    #   漏这一步会让 Path-a 完全建立在旧数上（实测 R3 仍报 0.624 而非 0.285）。
    try:
        npca = C.new_pca()
        fix = {(r.model, r.dataset): (r.R1, r.R3, r.H_var)
               for r in npca.itertuples()}
        n_fix = 0
        for i, r in merged.iterrows():
            k = (r["model"], r.dataset)
            if k in fix:
                merged.at[i, "r1"], merged.at[i, "R3"], merged.at[i, "H_var"] = fix[k]
                n_fix += 1
        print(f"[r05] 已用重抽值替换 {n_fix} 行（GFM/MTP×6 数据集）")
    except Exception as e:                                         # noqa: BLE001
        print(f"[r05][WARN] 未能替换重抽值，结果将基于归档旧数：{e}")

    # 找列名（不同版本命名不一）
    def pick(cands):
        for c in cands:
            if c in merged.columns:
                return c
        return None

    c_model = pick(["model", "Model"])
    c_fr = pick(["frechet_sq_mean", "frechet_sq", "d2_frechet", "mmd"])
    colmap = {
        "R1": pick(["r1", "R1", "R_1"]),
        "R3": pick(["R3", "R_3"]),
        "H_var": pick(["H_var", "Hvar", "H_var_mean"]),
        "R_mean": pick(["R_mean", "Rmean"]),
        "d2_Frechet": c_fr,
    }
    print("取用的列：", colmap)

    # 若 merged 里没有 Fréchet，回落到 r03 的输出
    if colmap["d2_Frechet"] is None:
        p3 = os.path.join(C.OUT, "R03_frechet_model.csv")
        if os.path.exists(p3):
            f3 = pd.read_csv(p3, encoding="utf-8-sig")[["model", "frechet_unified"]]
            merged = merged.merge(f3, left_on=c_model, right_on="model",
                                  how="left")
            colmap["d2_Frechet"] = "frechet_unified"
            print("  Fréchet 取自 R03 输出（统一标准化主方案）")
        else:
            # 次选：per-model 汇总表里的归档 Fréchet（逐对标准化口径）
            try:
                pm = C.table("feature_space_metrics_summary_per_model.csv")
                pm = pm[["model", "frechet_sq_mean"]]
                merged = merged.merge(pm, left_on=c_model, right_on="model",
                                      how="left")
                colmap["d2_Frechet"] = "frechet_sq_mean"
                print("  Fréchet 取自 feature_space_metrics_summary_per_model.csv"
                      "（归档、逐对标准化口径；跑完 r03 后会被统一标准化值取代）")
            except Exception as e:                                 # noqa: BLE001
                print(f"  [WARN] 找不到 Fréchet 列，先跑 r03：{e}")
    if colmap["R_mean"] is None:
        merged["R_mean"] = np.nan

    # 范式与家族
    meta = C.table("S5_model_params.csv")
    fam = dict(zip(meta.model_name, [family_of(m) for m in meta.model_name]))
    par = dict(zip(meta.model_name, meta.paradigm))
    merged["family"] = merged[c_model].map(fam)
    merged["paradigm"] = merged[c_model].map(par)

    metrics = ["R1", "R3", "H_var", "d2_Frechet"]
    if args.include_rmean:
        metrics.append("R_mean")

    rows = []
    for mt in metrics:
        col = colmap.get(mt)
        if col is None or col not in merged.columns:
            print(f"  [skip] {mt}：缺列")
            continue
        d = merged.dropna(subset=[col, "paradigm", "family"])
        if d[c_model].nunique() < 10:
            print(f"  [skip] {mt}：仅有 {d[c_model].nunique()} 个模型有该指标，"
                  f"不足以估计（多半是 r03 未完成），先跳过")
            continue
        if d[c_model].nunique() != 32:
            print(f"  [warn] {mt}: 模型数 {d[c_model].nunique()}，聚合口径需确认")
        agg = d.groupby([c_model, "paradigm", "family"], as_index=False)[col].mean()
        y = agg[col].values.astype(float)
        par_v = agg.paradigm.values
        X = np.column_stack([
            np.ones(len(agg)),
            (par_v == "SS-Discriminative").astype(float),
            (par_v == "MIM").astype(float)])
        beta, se, G, n, k = cr1_ols(X, y, agg.family.values)
        tcrit = stats.t.ppf(0.975, n - 2)
        for name, b, s in (("SS-Discriminative", beta[1], se[1]),
                           ("MIM", beta[2], se[2])):
            tval = b / s if s > 0 else np.nan
            p = 2 * stats.t.sf(abs(tval), n - 2) if np.isfinite(tval) else np.nan
            rows.append(dict(metric=mt, paradigm=name, a=round(b, 4),
                             se=round(s, 4), t=round(tval, 3),
                             p=round(p, 4), df=n - 2, n_models=n, n_clusters=G,
                             ci_low=round(b - tcrit * s, 4),
                             ci_high=round(b + tcrit * s, 4)))
            print(f"  {mt:12s} {name:18s} a={b:+.4f} (SE {s:.4f}) "
                  f"p={p:.3f}  df={n - 2}")

    C.write_csv(rows, "R05_path_a.csv", ["metric", "paradigm"])
    note = os.path.join(C.OUT, "R05_path_a_note.txt")
    with open(note, "w", encoding="utf-8") as f:
        f.write("S31a 差异摘要\n")
        f.write(f"本次指标：{metrics}\n")
        f.write("主文口径为 R1/R3/H_var/d2_Frechet 四项，R_mean 排除；\n")
        f.write("若本表含 d2_Frechet，则 SM S31a 的 R_mean 行应删除，\n")
        f.write("并把『MIM→R_mean 最接近阈值』这句话改成新口径下最接近的一项。\n")
    print(f"写出 {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
