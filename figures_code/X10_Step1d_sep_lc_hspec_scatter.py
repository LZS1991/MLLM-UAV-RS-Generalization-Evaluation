# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SEP LC-Hspec 散点图（论文 Fig. 4 升级版，阶段 1d，v3 终稿版）
===============================================================
**用途**：绘制 32 个模型在 $\\overline{LC}$（低频集中度）与
$\\bar{H}_{\\text{spec}}$（频谱熵）平面上的散点图，替代原 LC 条形排名图
（论文 §5.2 Feature-coordinate SEP）。
**背景**（来自 10_Step1_sep_spectral_analysis.py）：
- 特征为 (N, dim) 全局向量，L2 归一化
- 使用 1D-FFT 沿特征维度分析
- K=10 对数间隔频段（np.logspace）
- 指标：LC（低频集中度）、H_spec（归一化频谱熵，理论上限 1）
**设计动机**（对应 问题-202608201748.md 第 2 节）：
- 原条形图只能表达 LC 排名，正文需用 ~150 词描述 GFM/MTP 与
  RSP-ResNet-50 / Sentinel2-SwinB-MI 的二维分离模式；
- 散点图将二维模式一图呈现：健康带（低 LC + 高 H_spec）容纳
  DINOv3、GFM、MTP；坐标坍缩角（高 LC + 低 H_spec）仅容纳
  RSP-ResNet-50 与 Sentinel2-SwinB-MI。
**标注防压盖 v3**（本版，确定性 / 零依赖 / 无交叉）：
- 固定标签槽：标签人工固定于经验证空白区，从源头杜绝文字压点、文字压文字；
- 折线引线：肘形引线采用“水平段 + 垂直段”，水平段异高、垂直段异列，
  几何上保证引线之间永不交叉；
- 图层规则：引线 zorder=2 低于散点（zorder=3），引线从圆点背后穿过，绝不切点；
- 白色描边（halo）保证文字可读性。
**输入**：
支撑数据/10_频谱信息瓶颈分析/results/10_Step1_sep_spectral_analysis/sep_spectral_summary.csv
**输出**：
result/fig_lc_hspec_scatter.png
**Author**: SEP scatter (based on 10_Step1 core functions)
**Created**: 2026-08-20
"""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from utils.palette import GROUP_ORDER, GROUP_COLORS, journal_style

journal_style(base_size=9, dpi=1200)

# ---- Path configuration ----
BASE = LEGACY_MANUSCRIPT_DIR
SEP = os.path.join(
    BASE, "支撑数据", "10_频谱信息瓶颈分析", "results",
    "10_Step1_sep_spectral_analysis", "sep_spectral_summary.csv")
OUT = os.path.join("result", "fig_lc_hspec_scatter.png")

# ---- Paradigm x domain group mapping (cf. Table IV) ----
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

# ---- Read data (GBK encoding) ----
df = pd.read_csv(SEP, encoding="gbk")

def ok_success(v):
    """成功数列被误解析为日期（如 '6月6日' / '1月1日'），仅保留含 '6' 的行。"""
    s = str(v)
    return ("6" in s) and ("month" in s or len(s) >= 2)

df["ok"] = df["遥感_成功数"].map(ok_success)
df = df[df["ok"]]
df = df[df["遥感_平均LC"].notna()]  # 剔除自然域缺失行
lc = pd.to_numeric(df["遥感_平均LC"], errors="coerce")
hs = pd.to_numeric(df["遥感_平均H_spec"], errors="coerce")
df = df.assign(LC=lc, Hspec=hs).dropna(subset=["LC", "Hspec"])
df["group"] = [get_group(r["Model"], r["paradigm"], r["domain"]) for _, r in df.iterrows()]

# ---- Group colors (from utils.palette) ----
fig, ax = plt.subplots(figsize=(6.6, 5.2))

# ---- Layout parameters ----
# v4: remove two filled regions and two reference lines
# These region labels and fills are removed to avoid implying an ordering.
ax.tick_params(labelsize=10)

# ---- Scatter points ----
for g in GROUP_ORDER:
    sub = df[df.group == g]
    if len(sub):
        ax.scatter(sub.LC, sub.Hspec, s=40, color=GROUP_COLORS[g], label=g,
                   edgecolor="white", linewidth=0.4, zorder=3)

# ---- Fix axis limits ----
ax.set_xlim(0.0, 1.02)
ax.set_ylim(0.0, 1.02)

# ---- Anchor annotation v3 (fixed label slots and elbow leaders) ----
HALO = [pe.withStroke(linewidth=1.5, foreground="white")]
LINE_KW = dict(color="0.45", lw=0.6, zorder=2, solid_capstyle="round")  # 低于散点(3)

# (model, label, slot x, slot y, alignment, leader type) straight=fan-out line / elbow=HV polyline
CALLOUTS = [
    # Upper-left dense cluster: fan out in four quadrants
    ("DINOv3-ViT-Large-lvd1689m", "DINOv3-L", 0.180, 0.800, "right", "elbow"),
    ("DINOv3-ViT-Base-lvd1689m", "DINOv3-B",  0.180, 0.750, "right", "elbow"),
    ("GFM_SwinB",                "GFM",       0.180, 0.700, "right", "elbow"),
    ("MTP_ViT_B_RVSA",           "MTP-B",     0.180, 0.560, "right",  "elbow"),
    # Lower-right collapse corner: leader routed to lower-left blank area
    ("Sentinel2_SwinB_MI_RGB",   "Sentinel-2-SwinB-MI", 0.620, 0.145, "right", "elbow"),
    ("RSP-RN-50",                "RSP-ResNet-50",      0.620, 0.070, "right", "elbow"),
]

for model, tag, tx, ty, ha, style in CALLOUTS:
    r = df[df["Model"] == model]
    if not len(r):
        continue
    px, py = float(r.LC.values[0]), float(r.Hspec.values[0])
    if style == "elbow":
        x0 = tx + 0.012 if ha == "right" else tx - 0.012   # 与文字留间隙
        ax.plot([x0, px, px], [ty, ty, py], **LINE_KW)     # 水平段→垂直段
    else:
        ax.plot([tx, px], [ty, py], **LINE_KW)
    ax.text(tx, ty, tag, fontsize=10, color="#2c2c2a", ha=ha, va="center",
            zorder=4, path_effects=HALO)

ax.set_xlabel(r"$\overline{LC}$  (Low-Frequency Concentration)")
ax.set_ylabel(r"$\bar{H}_{\mathrm{spec}}$  (Fourier-Spectrum Entropy)")
ax.legend(loc="center left", bbox_to_anchor=(0.7, 0.81), fontsize=9, handletextpad=0.4, labelspacing=0.35)
fig.subplots_adjust(right=0.78)
save_both(fig, OUT, bbox_inches="tight", pad_inches=0.05)
# Submission figure: write to the ISPRS images directory
FIG_OUT = os.path.join(
    MANUSCRIPT_DIR, "images",
    "Fig_06_LC_Hspec_Diagnostic_Plane.jpg")
os.makedirs(os.path.dirname(FIG_OUT), exist_ok=True)
save_both(fig, FIG_OUT, dpi=600, bbox_inches="tight", pad_inches=0.05,
            pil_kwargs={"quality": 95})
plt.close(fig)
print("saved:", OUT)
print("saved:", FIG_OUT)

# ---- Print anchor coordinates (for Table V cross-check) ----
print("\n=== anchor coordinates ===")
_callout_models = {c[0] for c in CALLOUTS}
for _, r in df.iterrows():
    m = r["Model"]
    if m in _callout_models:
        print(f"{m:<35} LC={r.LC:.3f}  Hspec={r.Hspec:.3f}  group={r.group}")