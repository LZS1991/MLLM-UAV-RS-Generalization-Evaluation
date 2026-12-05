# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Redraw Fig. 10 with the Eq.(3) H_var (the caption already claims Eq.(3))."""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(MANUSCRIPT_DIR)
ARCH = ROOT / "_archive_20261129" / "02_历史快照与旧流程" / "_archive_process_20261123" / "revisions" / "_rev20261117"
T = ROOT / "supporting_materials" / "tables"
DS = {"AID", "Million_AID", "NWPU-RESISC45", "MLRSNetDataset", "UCMerced_LandUse", "HelloRS32"}

eq3 = {}
for r in csv.DictReader(open(T / "H_var_recomputed_per_dataset.csv", encoding="utf-8-sig")):
    if r["dataset"] in DS:
        eq3[(r["model"], r["dataset"])] = float(r["H_var"])

rows = list(csv.DictReader(open(ARCH / "out_s27.csv", encoding="utf-8-sig")))
mlt = {r["model"]: r["group"] for r in csv.DictReader(open(T / "S20.5_model_level_table.csv", encoding="utf-8-sig"))}
keep = {"SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "Sup(N)"}

pts = []
for r in rows:
    g = mlt.get(r["model"])
    if g not in keep:
        continue
    key = (r["model"], r["dataset"])
    if key not in eq3:
        raise SystemExit(f"missing Eq3 H_var for {key}")
    pts.append(dict(group=g, dataset=r["dataset"], h=eq3[key], acc=float(r["acc"]) * 100))

print("points", len(pts), "x range", min(p["h"] for p in pts), max(p["h"] for p in pts))

COL = {"SS-Disc(N)": "#1f6fb4", "SS-Disc(RS)": "#5fb3e8", "MIM(N)": "#e8a200",
       "MIM(RS)": "#d95f02", "Sup(N)": "#1b9e77"}
MK = {"AID": "p", "NWPU-RESISC45": "s"}

plt.rcParams.update({"font.size": 12, "axes.labelsize": 13})
# Reset to matplotlib default font family and math font set
plt.rcParams['font.family'] = plt.rcParamsDefault['font.family']
plt.rcParams['mathtext.fontset'] = plt.rcParamsDefault['mathtext.fontset']
fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=1200)
ax.set_facecolor("white")
ax.grid(True, ls=":", lw=0.8, color="0.82", zorder=0)
for g in COL:
    for ds in MK:
        sub = [p for p in pts if p["group"] == g and p["dataset"] == ds]
        if not sub:
            continue
        ax.scatter([p["h"] for p in sub], [p["acc"] for p in sub], s=95, marker=MK[ds],
                   color=COL[g], edgecolor="white", linewidth=0.8, zorder=3)
ax.set_xlabel(r"Frozen-Feature Variance Entropy $H_{\mathrm{var}}$ (nats)")
ax.set_ylabel("Partially Fine-Tuned Top-1 Accuracy (%)")
ax.set_ylim(70, 100)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

h1 = [Line2D([], [], marker="o", ls="", ms=9, color=c, label=g) for g, c in COL.items()]
h2 = [Line2D([], [], marker=MK[d], ls="", ms=9, color="0.35", label=d) for d in MK]
l1 = ax.legend(handles=h1, title="Group (color)", loc="lower right", frameon=True,
               fontsize=9, title_fontsize=9.5)
l1.get_frame().set_edgecolor("0.6")
ax.add_artist(l1)
l2 = ax.legend(handles=h2, title="Dataset (marker)", loc="center right",
               bbox_to_anchor=(1.0, 0.42), frameon=True, fontsize=9, title_fontsize=9.5)
l2.get_frame().set_edgecolor("0.6")
fig.tight_layout()
out = ROOT / "images" / "Fig_10_Hvar_External_Validity.jpg"
out = save_both(fig, out, dpi=1200, facecolor="white", pil_kwargs={"quality": 95})
print("saved", out, out.stat().st_size)
