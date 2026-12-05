#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r06_build_tables.py：拼装三张正文表所需的组级与模型级数值

只替换受影响的 3 个模型，其余 29 个沿用归档，保证与既有表格可对账。

输入
----
    R01_knn_official_repaired.csv   （先跑 r01；k=5 的行）
    feature_space_metrics_summary_per_dataset.csv
    revision_out/C_metrics_new.csv  （重抽后的 R1/R3/H_var，09 轮产出）
    S5_model_params.csv             （paradigm / domain）

输出
----
    R06_model_metrics.csv   32 模型：R1 / R3 / H_var / k-NN（旧、新）
    R06_group_metrics.csv   9 组：组内均值、成员数、CoV(R3)
    R06_latex_pca.tex       tab:pca 可替换行
    R06_latex_cluster.tex   tab:cluster 可替换行（k-NN 列）
    R06_rank_check.csv      三个受影响模型的 32 模型名次
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402
from r04_icc_typeii import family_of                                # noqa: E402
from r02_cka_update import get_group                                # noqa: E402



def main():
    C.preflight()
    C.require_tables("r06")
    C.info()
    per = C.table("feature_space_metrics_summary_per_dataset.csv")
    meta = C.table("S5_model_params.csv")[
        ["model_name", "paradigm", "domain"]].rename(columns={"model_name": "model"})

    # ---- 1. 重抽后的 R1/R3/H_var ----
    new = C.new_pca()
    fixr = {(r.model, r.dataset): (r.R1, r.R3, r.H_var) for r in new.itertuples()}
    per = per.copy()
    per["is_new"] = [1 if (r.model, r.dataset) in fixr else 0
                     for r in per.itertuples()]
    for i, r in per.iterrows():
        k = (r.model, r.dataset)
        if k in fixr:
            per.at[i, "r1"], per.at[i, "R3"], per.at[i, "H_var"] = fixr[k]

    # ---- 2. 官方口径 k-NN（旧值 + 3 模型新值）----
    old = C.table("S13.2_kNN_metrics_summary.csv")
    old = old[old.k == 5][["Model", "Dataset", "Top1_mean"]].rename(
        columns={"Model": "model", "Dataset": "dataset", "Top1_mean": "knn_old"})
    r01 = os.path.join(C.OUT, "R01_knn_official_repaired.csv")
    if os.path.exists(r01):
        nw = pd.read_csv(r01, encoding="utf-8-sig")
        nw = nw[nw.k == 5][["Model", "Dataset", "Top1_mean"]].rename(
            columns={"Model": "model", "Dataset": "dataset",
                     "Top1_mean": "knn_new"})
    else:
        print("[WARN] 缺 R01 输出，knn_new 置空（先跑 r01_official_knn.py）")
        nw = pd.DataFrame(columns=["model", "dataset", "knn_new"])

    knn = old.merge(nw, on=["model", "dataset"], how="left")
    knn["knn"] = knn.knn_new.fillna(knn.knn_old)

    # ---- 3. 模型级 ----
    # per 与 meta 都有 paradigm/domain，直接 merge 会变成 paradigm_x/y，
    # 后面 r.paradigm 就取不到（实测 AttributeError）。先重命名 meta 的两列。
    meta2 = meta.rename(columns={"paradigm": "par_meta", "domain": "dom_meta"})
    per2 = per.drop(columns=[c for c in ("paradigm", "domain") if c in per.columns])
    mm = (per2.merge(meta2, on="model", how="left")
             .merge(knn.groupby(["model", "dataset"], as_index=False)
                    .agg(knn_old=("knn_old", "mean"), knn=("knn", "mean")),
                    on=["model", "dataset"], how="left")
             .rename(columns={"par_meta": "paradigm", "dom_meta": "domain"}))
    mm["group"] = [get_group(r.model, r.paradigm, r.domain) for r in mm.itertuples()]
    model_level = mm.groupby(["model", "group"], as_index=False).agg(
        R1=("r1", "mean"), R3=("R3", "mean"), H_var=("H_var", "mean"),
        knn_old=("knn_old", "mean"), knn=("knn", "mean"), n_ds=("dataset", "nunique"))
    model_level["d_feat"] = [int(C.feat(r.model, "AID").shape[1])
                             for r in model_level.itertuples()]
    model_level = model_level.round(4)
    C.write_csv(model_level.to_dict("records"), "R06_model_metrics.csv", ["model"])

    # ---- 4. 组级 ----
    grp = model_level.groupby("group", as_index=False).agg(
        N=("model", "nunique"), R1=("R1", "mean"), R3=("R3", "mean"),
        H_var=("H_var", "mean"), knn_old=("knn_old", "mean"), knn=("knn", "mean"))
    grp["CoV_R3"] = [
        float(model_level[model_level.group == g].R3.std(ddof=1)
              / model_level[model_level.group == g].R3.mean())
        if n > 1 else np.nan
        for g, n in zip(grp.group, grp.N)]
    grp = grp.round(4).sort_values("knn")
    C.write_csv(grp.to_dict("records"), "R06_group_metrics.csv", ["group"])
    print("\n九组（k-NN 升序）")
    print(grp[["group", "N", "R1", "R3", "H_var", "CoV_R3", "knn_old", "knn"]]
          .to_string(index=False))

    # ---- 5. LaTeX 行 ----
    p1 = os.path.join(C.OUT, "R06_latex_pca.tex")
    with open(p1, "w", encoding="utf-8") as f:
        for r in grp.sort_values("group").itertuples():
            cov = "---" if not np.isfinite(r.CoV_R3) else f"{r.CoV_R3:.3f}"
            f.write(f"\t\t{r.group} & {r.N} & {r.R1:.3f} & {r.R3:.3f} & {cov} "
                    f"& {r.H_var:.3f} \\\\\n")
    p2 = os.path.join(C.OUT, "R06_latex_cluster.tex")
    with open(p2, "w", encoding="utf-8") as f:
        for r in grp.sort_values("group").itertuples():
            f.write(f"\t\t{r.group} & {r.N} & {r.knn:.2f} \\\\\n")
    print(f"\nLaTeX 行：{p1}\n           {p2}")

    # ---- 6. 名次核对 ----
    rk = model_level.sort_values("knn", ascending=False).reset_index(drop=True)
    chk = []
    for m in C.FIXED:
        i_new = int(rk.index[rk.model == m][0]) + 1
        rk_old = model_level.sort_values("knn_old", ascending=False).reset_index(drop=True)
        i_old = int(rk_old.index[rk_old.model == m][0]) + 1
        chk.append(dict(model=m, rank_old=i_old, rank_new=i_new,
                        knn_old=float(rk_old[rk_old.model == m].knn_old.iloc[0]),
                        knn_new=float(rk[rk.model == m].knn.iloc[0])))
        print(f"  {m:22s} 旧 {i_old:2d}/32 -> 新 {i_new:2d}/32")
    C.write_csv(chk, "R06_rank_check.csv", ["model"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
