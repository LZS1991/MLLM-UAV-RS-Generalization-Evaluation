#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCA R3 组内 per-model CoV 计算（论文 Table IV 新列，阶段 1e）
===============================================================

**用途**：计算 9 个 Paradigm×Domain 组在 $\\bar{R}_3$ 上的 per-model
变异系数（CoV = SD / mean，跨模型口径），支撑论文 Table IV 的
CoV($\\bar{R}_3$) 列（对应 问题-202608201748.md 第 1 节）。

**口径说明**：
- 与正文一致的 per-model 口径：每组取各模型 6 数据集 $R_3$ 均值，
  再在组内模型间计算 CoV（非组 SD/均值口径）；
- 单模型组（MIM(RS-GFM)）CoV 无定义，表中以 --- 表示。

**校验基准**：正文原句 CoV 0.025–0.178（natural-scene 三组）、
SS-Disc(RS)=0.303、Sup(RS)=0.393，本脚本输出与其完全一致。

**输入**：
  支撑数据/9_统计验证/9.0 通用数据准备：模型级聚合/feature_space_metrics_summary_per_model.csv

**输出**：控制台表格（9 组 CoV + 锚点模型坐标核对）

**Author**: PCA group CoV (based on 9_Step0 general data preparation)
**Created**: 2026-08-20
"""
import os
import pandas as pd
import numpy as np

# ---- 路径配置 ----
BASE = r"f:\03-论文写作\20260501 多模态大模型提取各类图像的能力分析\07_Manuscript_latex"
SUM = os.path.join(
    BASE, "支撑数据", "9_统计验证", "9.0 通用数据准备：模型级聚合",
    "feature_space_metrics_summary_per_model.csv")

df = pd.read_csv(SUM)


# ---- 范式×域分组映射（与论文 Table IV 一致）----
def get_group(model, paradigm, domain):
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


df["group"] = [get_group(r.model, r.paradigm, r.domain) for r in df.itertuples()]

GROUP_ORDER = ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "MIM(RS-GFM)",
               "Sup(N)", "Sup(RS)", "Sup(RS-MTP)", "Sup(Aer)"]

print(f"{'Group':<14}{'N':>3}{'R3_mean':>9}{'R3_SD':>9}{'CoV':>8}   models")
for g in GROUP_ORDER:
    sub = df[df.group == g]
    if len(sub) == 0:
        continue
    r3 = sub.R3_mean.values
    mean, sd = r3.mean(), r3.std(ddof=1)
    cov = sd / mean if mean != 0 else np.nan
    print(f"{g:<14}{len(sub):>3}{mean:>9.3f}{sd:>9.3f}{cov:>8.3f}   "
          f"{', '.join(sub.model.tolist())}")

# ---- 锚点模型坐标核对（支撑论文 Table V 诊断锚点表）----
anchors = ["RSP-RN-50", "RSP-VitAEv2-S", "facebook-convnext-large",
           "GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA",
           "Sentinel2_SwinB_MI_RGB", "DINOv3-ViT-Base-lvd1689m",
           "DINOv3-ViT-Large-lvd1689m"]
print("\n=== anchor verification (R3_mean / d2Fréchet) ===")
for a in anchors:
    r = df[df.model == a]
    if len(r):
        print(f"{a:<35} R3={r.R3_mean.values[0]:.3f}  d2={r.MMD_mean.values[0]:.1f}")
    else:
        print(f"{a:<35} NOT FOUND")
