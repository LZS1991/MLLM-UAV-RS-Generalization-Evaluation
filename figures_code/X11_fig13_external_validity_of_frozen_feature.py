# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Generate the external-validity scatter plot (H_var vs fine-tuned Top-1).

Partial fine-tuning protocol (2026-09-03 update):
- 20 observations = 10 models x 2 datasets (AID, NWPU-RESISC45).
- Each backbone is partially fine-tuned by unfreezing the last k tail blocks
  (k in {1,2,3}) while all downsampling / patch-merging layers stay frozen;
  the representative accuracy uses the middle budget k = 2.
- Colour encodes the paradigm x domain group (7 groups), marker shape encodes
  the dataset.

2026-09-07 方案A revision: H_var recomputed strictly per Eq.(3) of the main text
  H_var = -sum_i p_i ln p_i  over normalized PCA eigenvalues p_i = lambda_i / Lambda
  from the cached per-dataset feature matrices (z-score -> cov -> eigvalsh).
  Source: supporting_materials/tables/H_var_recomputed_per_dataset.csv
          (workspace: the legacy manuscript tree, see LEGACY_MANUSCRIPT_DIR)
  With the corrected H_var the pooled Spearman rho = +0.101 (p = 0.673),
  Kendall tau = -0.032 (p = 0.873); per-dataset rho = +0.067 (AID) and +0.079
  (NWPU-RESISC45). The legacy pipeline H_var (+0.725 / p<0.001) is obsolete.
fine-tuned accuracy (k=2 mean_acc): 10_Step5_External_Validity/finetune_results.json
"""
from result_saver import save_both
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---- self-contained style / palette (project palette.py may be absent) ----
try:
    from utils.palette import journal_style, GROUP_COLORS
except Exception:
    def journal_style(base_size=9, dpi=600):
        plt.rcdefaults()
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": base_size,
            "pdf.fonttype": 42, "ps.fonttype": 42,   # editable TrueType fonts
            "savefig.dpi": dpi, "figure.dpi": dpi,
        })
    GROUP_COLORS = {
        "SS-Disc(N)": "#2b6cb0", "SS-Disc(RS)": "#2c7a7b", "MIM(N)": "#805ad5",
        "MIM(RS)": "#d69e2e", "MIM(RS-GFM)": "#c53030", "Sup(N)": "#38a169",
        "Sup(RS)": "#dd6b20", "Sup(RS-MTP)": "#d53f8c", "Sup(Aer)": "#718096",
    }

GROUP_ORDER = ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)",
               "MIM(RS-GFM)", "Sup(N)", "Sup(RS-MTP)"]

# 20 observations: 10 models x 2 datasets (AID, NWPU-RESISC45)
# columns: (group, model, dataset, H_var_raw[Eq.(3), 2026-09-07], k=2 mean_acc)
data = [
    ("SS-Disc(N)",     "DINOv3-ViT-Base-lvd1689m",   "AID",           4.340666, 0.9870),
    ("SS-Disc(N)",     "DINOv3-ViT-Base-lvd1689m",   "NWPU-RESISC45", 4.519067, 0.9695),
    ("SS-Disc(RS)",    "DINOv3-ViT-Large-sat493m",   "AID",           4.662743, 0.9799),
    ("SS-Disc(RS)",    "DINOv3-ViT-Large-sat493m",   "NWPU-RESISC45", 4.683335, 0.9663),
    ("SS-Disc(RS)",    "RSP-VitAEv2-S",              "AID",           4.633430, 0.9769),
    ("SS-Disc(RS)",    "RSP-VitAEv2-S",              "NWPU-RESISC45", 4.702181, 0.9544),
    ("MIM(N)",         "facebook-vit-mae-base",      "AID",           4.700421, 0.9648),
    ("MIM(N)",         "facebook-vit-mae-base",      "NWPU-RESISC45", 4.713790, 0.9350),
    ("MIM(RS)",        "SelectiveMAE-ViT-Base-13M",  "AID",           4.458723, 0.9793),
    ("MIM(RS)",        "SelectiveMAE-ViT-Base-13M",  "NWPU-RESISC45", 4.506898, 0.9645),
    ("MIM(RS-GFM)",    "GFM_SwinB",                  "AID",           2.813835, 0.7429),
    ("MIM(RS-GFM)",    "GFM_SwinB",                  "NWPU-RESISC45", 2.954998, 0.7617),
    ("Sup(N)",         "google-vit-base",            "AID",           5.124959, 0.9535),
    ("Sup(N)",         "google-vit-base",            "NWPU-RESISC45", 5.132442, 0.9401),
    ("Sup(N)",         "facebook-convnext-base",     "AID",           4.996778, 0.9705),
    ("Sup(N)",         "facebook-convnext-base",     "NWPU-RESISC45", 5.015434, 0.9487),
    ("Sup(N)",         "microsoft-swinv2-base",      "AID",           5.150139, 0.9631),
    ("Sup(N)",         "microsoft-swinv2-base",      "NWPU-RESISC45", 5.073803, 0.9427),
    ("Sup(RS-MTP)",    "MTP_ViT_B_RVSA",             "AID",           2.803025, 0.8091),
    ("Sup(RS-MTP)",    "MTP_ViT_B_RVSA",             "NWPU-RESISC45", 2.680550, 0.8245),
]

dataset_marker = {"AID": "p", "NWPU-RESISC45": "s"}

# Apply journal style (Arial, compact, dpi=600)
journal_style(base_size=9, dpi=600)

fig, ax = plt.subplots(figsize=(4.6, 3.5))
for group, model, ds, hv, acc in data:
    ax.scatter(hv, acc * 100,
               s=68,
               c=GROUP_COLORS[group],
               marker=dataset_marker[ds],
               edgecolors="white",
               linewidths=0.7,
               zorder=3)


ax.set_xlabel(r"Frozen-Feature Variance Entropy  $H_{\mathrm{var}}$")
ax.set_ylabel("Partially Fine-Tuned Top-1 Accuracy (%)")
ax.tick_params(labelsize=10)
ax.set_xlim(2.5, 5.4)
ax.set_ylim(70, 100)
ax.grid(True, ls=":", lw=0.4, color="0.82", alpha=0.8)
ax.set_axisbelow(True)

# ---- Merged legend (option B): single frame with bold group headings ----
LEG_KW = dict(fontsize=9, handletextpad=0.4, labelspacing=0.35)

group_handles = [Line2D([0], [0], marker="o", ls="", color=GROUP_COLORS[g],
                        markerfacecolor=GROUP_COLORS[g], markeredgecolor="white",
                        markeredgewidth=0.7, markersize=7, label=g)
                 for g in GROUP_ORDER]
ds_handles = [Line2D([0], [0], marker="p", ls="", color="#555555",
                     markerfacecolor="#555555", markeredgecolor="white",
                     markersize=7, label="AID"),
              Line2D([0], [0], marker="s", ls="", color="#555555",
                     markerfacecolor="#555555", markeredgecolor="white",
                     markersize=7, label="NWPU-RESISC45")]

def _hdr(s):
    """Empty handle used as a bold legend heading; draws no marker."""
    return Line2D([0], [0], ls="", marker="", color="none", label=s)

handles = ([_hdr("Group (color)")] + group_handles +
           [_hdr("Dataset (marker)")] + ds_handles)
leg = ax.legend(handles=handles, loc="lower right", **LEG_KW)
for txt in leg.get_texts():
    if txt.get_text() in ("Group (color)", "Dataset (marker)"):
        txt.set_fontweight("bold")

fig.tight_layout()
os.makedirs("result", exist_ok=True)
out = "result/fig_ext_validity_Hvar_vs_finetuned.png"
save_both(fig, out, dpi=1200, bbox_inches="tight", facecolor="white", pad_inches=0.05)
print("saved", out)
