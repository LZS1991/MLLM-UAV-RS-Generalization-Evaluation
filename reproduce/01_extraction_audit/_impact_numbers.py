#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""_impact_numbers.py：一次性算出报告里所有聚合数字，避免多次手算不一致

输出：revision_out/impact_numbers.csv（长表）+ 屏幕分组打印

关键约定
--------
* 「旧」= 归档 `feature_space_metrics_summary_per_dataset.csv` + `kNN_metrics_summary.csv`
* 「新」= `C_metrics_new.csv`（18 格，我的 k-NN 实现）
* 由于两套 k-NN 实现存在系统偏差，另给一列「新（校正到官方标尺）」：
  按模型加回实测偏差 GFM +1.55 / MTP-B +0.47 / MTP-L +0.41 点。
  这只是量级补偿，不是等价替换；正式替换须用官方脚本重跑（见报告 §8-0）。
"""
import os
import sys

import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common                                                       # noqa: E402

# 本机数据在 G:，而 utils/config.py 现指向另一台机器的 E:（跨机同步所致）。
# 这是本地临时回退，只在本分析脚本内生效，不改 config.py。
if not os.path.isdir(common.config.DATASET_DIR):
    _alt = common.config.DATASET_DIR.replace("E:/", "G:/", 1)
    if os.path.isdir(_alt):
        common.config.DATASET_DIR = _alt
        common.config.RESULT_DIR = common.config.RESULT_DIR.replace("E:/", "G:/", 1)
        common.config.TORCH_WEIGHTS_PATH = common.config.TORCH_WEIGHTS_PATH.replace("E:/", "G:/", 1)
        common.config.CUSTOM_CACHE_DIR = common.config.CUSTOM_CACHE_DIR.replace("E:/", "G:/", 1)
        common.config.vfm_feature_cache_dir_cls = os.path.join(
            common.config.RESULT_DIR,
            "cache/00_Step1_VFM_classification_extraction_features")
        print(f"[local] 路径回退到 {common.config.RESULT_DIR}")

R = os.path.join(common.config.RESULT_DIR, "results")
SUM = os.path.join(R, "09_Step0_general_data_preparation",
                   "feature_space_metrics_summary_per_dataset.csv")
KNN = os.path.join(R, "07_Step2_K-NN_non_parametric_feature_discriminability_evaluation",
                   "kNN_metrics_summary.csv")
NEW = os.path.join(REPO, "revision_out", "C_metrics_new.csv")

BIAS = {"GFM_SwinB": 1.55, "MTP_ViT_B_RVSA": 0.47, "MTP_ViT_L_RVSA": 0.41}


def get_group(model, par, dom):
    """与 X11_figP1_pca_domain_delta_spearman_chain.py L45-68 一致。"""
    m = model.lower()
    if "gfm" in m:
        return "MIM(RS-GFM)"
    if "mtp" in m:
        return "Sup(RS-MTP)"
    if par == "SS-Discriminative" and dom == "NaturalScene":
        return "SS-Disc(N)"
    if par == "SS-Discriminative":
        return "SS-Disc(RS)"
    if par == "MIM" and dom == "NaturalScene":
        return "MIM(N)"
    if par == "MIM":
        return "MIM(RS)"
    if par == "Supervised" and dom == "NaturalScene":
        return "Sup(N)"
    if par == "Supervised" and dom == "RemoteSensingAerial":
        return "Sup(Aer)"
    if par == "Supervised":
        return "Sup(RS)"
    return "Other"


def load():
    s = pd.read_csv(SUM)
    s["group"] = [get_group(r.model, r.paradigm, r.domain) for r in s.itertuples()]
    k = pd.read_csv(KNN)
    k = (k[k.k == 5][["Model", "Dataset", "Top1_mean"]]
         .rename(columns={"Model": "model", "Dataset": "dataset",
                          "Top1_mean": "knn"}))
    s = s.merge(k, on=["model", "dataset"], how="left")
    n = pd.read_csv(NEW, encoding="utf-8-sig")
    fr = dict(zip(zip(n.model, n.dataset), n.R3))
    fh = dict(zip(zip(n.model, n.dataset), n.H_var))
    fk = dict(zip(zip(n.model, n.dataset), n.knn))
    out = {"old": s.copy(), "new": s.copy(), "newbc": s.copy()}
    for tag in ("new", "newbc"):
        d = out[tag]
        for i, r in d.iterrows():
            key = (r.model, r.dataset)
            if key in fr:
                d.at[i, "R3"] = fr[key]
                d.at[i, "H_var"] = fh[key]
                d.at[i, "knn"] = fk[key] + (BIAS.get(r.model, 0) if tag == "newbc" else 0)
    return out


def main():
    D = load()
    rows = []
    print("=" * 72)
    print("1) 逐格相关性（32 模型 × 6 数据集）")
    print("=" * 72)
    for tag, label in (("old", "旧归档"),
                       ("new", "新（我的实现）"),
                       ("newbc", "新（校正到官方标尺）")):
        d = D[tag]
        a = spearmanr(d.R3, d.knn)
        b = spearmanr(d.H_var, d.knn)
        print(f"  {label:22s} n={len(d)}  R3~kNN {a.statistic:+.3f} (p={a.pvalue:.3f})"
              f"   H~kNN {b.statistic:+.3f} (p={b.pvalue:.3f})")
        rows.append(dict(scope="all32", tag=tag, n=len(d),
                         rho_R3=a.statistic, p_R3=a.pvalue,
                         rho_H=b.statistic, p_H=b.pvalue))

    print("\n" + "=" * 72)
    print("2) 剔除受缺陷影响的模型后（用旧值，因这些模型特征未变）")
    print("=" * 72)
    for excl, label in (({"GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"}, "剔 GFM/MTP"),
                        ({"GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA",
                          "facebook-vit-mae-base", "facebook-vit-mae-large"}, "再剔 ViT-MAE")):
        d = D["old"][~D["old"].model.isin(excl)]
        a = spearmanr(d.R3, d.knn); b = spearmanr(d.H_var, d.knn)
        print(f"  {label:22s} n={len(d)}  R3~kNN {a.statistic:+.3f} (p={a.pvalue:.3f})"
              f"   H~kNN {b.statistic:+.3f} (p={b.pvalue:.3f})")
        rows.append(dict(scope=label, tag="old", n=len(d),
                         rho_R3=a.statistic, p_R3=a.pvalue,
                         rho_H=b.statistic, p_H=b.pvalue))

    print("\n" + "=" * 72)
    print("3) 九组均值（k-NN，升序）")
    print("=" * 72)
    g_old = D["old"].groupby("group").knn.mean()
    g_new = D["newbc"].groupby("group").knn.mean()
    gt = pd.DataFrame({"old": g_old, "new": g_new}).sort_values("new")
    for grp, r in gt.iterrows():
        n_members = D["old"][D["old"].group == grp].model.nunique()
        print(f"  {grp:14s} n={n_members}  {r.old:6.2f} -> {r.new:6.2f}   Δ{r.new - r.old:+.2f}")
        rows.append(dict(scope="group_knn_old", tag=grp, n=n_members, rho_R3=r.old))
        rows.append(dict(scope="group_knn_newbc", tag=grp, n=n_members, rho_R3=r.new))

    print("\n" + "=" * 72)
    print("4) 单模型 k-NN 名次（六数据集均值）")
    print("=" * 72)
    mo = D["old"].groupby("model").knn.mean().sort_values(ascending=False)
    mn = D["newbc"].groupby("model").knn.mean().sort_values(ascending=False)
    for m in ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]:
        print(f"  {m:16s} 旧 {list(mo.index).index(m)+1:2d}/{len(mo)} "
              f"({mo[m]:5.1f})  ->  新 {list(mn.index).index(m)+1:2d}/{len(mn)} ({mn[m]:5.1f})")
        rows.append(dict(scope="rank_old", tag=m, n=len(mo), rho_R3=mo[m]))
        rows.append(dict(scope="rank_newbc", tag=m, n=len(mn), rho_R3=mn[m]))

    print("\n" + "=" * 72)
    print("5) 几何极端性（32 模型均值）")
    print("=" * 72)
    d = D["new"]
    r3 = d.groupby("model").R3.mean().sort_values(ascending=False)
    hv = d.groupby("model").H_var.mean().sort_values()
    print(f"  R3 最高: {r3.index[0]} {r3.iloc[0]:.3f}；次高 {r3.index[1]} {r3.iloc[1]:.3f}"
          f"（比值 {r3.iloc[0]/r3.iloc[1]:.2f}）")
    print(f"  H_var 最低: {hv.index[0]} {hv.iloc[0]:.3f}；次低 {hv.index[1]} {hv.iloc[1]:.3f}"
          f"（比值 {hv.iloc[0]/hv.iloc[1]:.2f}）")

    out = os.path.join(REPO, "revision_out", "impact_numbers.csv")
    pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n写出 {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
