# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""Generate fig6_kNN_Paradigm_Comparison.png for TPAMI Feature-Space paper.

Figure 6 (Layer-3 frozen-feature validation), per paper caption (L553-554):
  (Left)  Clustering NMI/ARI grouped by Paradigm x Domain;
  (Right) k-NN Top-1 comparison and the k-NN-to-linear-probing accuracy
          drop for the DINOv3 series.

Data sources (authoritative SM tables):
  - supporting_materials/tables/S13.1_clustering_metrics.csv  (NMI/ARI)
  - supporting_materials/tables/S13.2_kNN_metrics_summary.csv (k-NN Top-1, k=5)
  - supporting_materials/other/S15_linear_probe_results.json (linear-probing Top-1)
  - 支撑数据/9统计验证/9.0.../feature_space_metrics_summary_per_model.csv (model->group)

NOTE on the k-NN->LP drop: values are reconstructed from the CURRENT SM tables
(S14 k=5 + S15). DINOv3-Base AID gives -17.47%, DINOv3-Large AID gives -7.99%,
DINOv3-Large-sat AID gives -19.64%. The manuscript text attributes -17.47% to
"DINOv3-Large" -- this is a model-identity mismatch (the -17.47% value belongs to
DINOv3-Base). The figure uses the data-derived values; the text label should be
corrected in the manuscript separately.
"""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

BASE = MANUSCRIPT_DIR
IMG = os.path.join(BASE, "images")

OUTPUT = "result"
SUM_CSV = os.path.join(BASE, "supporting_materials", "tables",
                       "feature_space_metrics_summary_per_model.csv")
CLUSTER_CSV = os.path.join(BASE, "supporting_materials", "tables", "S13.1_clustering_metrics.csv")
KNN_CSV = os.path.join(BASE, "supporting_materials", "tables", "S13.2_kNN_metrics_summary.csv")
LP_JSON = os.path.join(BASE, "supporting_materials", "other", "S15_linear_probe_results.json")

GROUP_ORDER = ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "MIM(RS-GFM)",
               "Sup(N)", "Sup(RS)", "Sup(RS-MTP)", "Sup(Aer)"]
GROUP_COLORS = {
    "SS-Disc(N)": "#2b6cb0", "SS-Disc(RS)": "#2c7a7b", "MIM(N)": "#805ad5",
    "MIM(RS)": "#d69e2e", "MIM(RS-GFM)": "#c53030", "Sup(N)": "#38a169",
    "Sup(RS)": "#dd6b20", "Sup(RS-MTP)": "#d53f8c", "Sup(Aer)": "#718096",
}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "figure.dpi": 1200, "savefig.dpi": 1200,
    "axes.spines.top": False, "axes.spines.right": False,
})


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


def model_to_group(model, lookup):
    if model in lookup:
        p, d = lookup[model]
        return get_group(model, p, d)
    return "Other"


def build_group_lookup():
    df = pd.read_csv(SUM_CSV)
    return {r.model: (r.paradigm, r.domain) for r in df.itertuples()}


def parse_mean(s):
    # "0.8163±0.0131" -> 0.8163
    return float(str(s).split("±")[0].strip())


def load_cluster_groups(lookup):
    """Resolve the statistic columns by name, never by position.

    Pre-existing bug: ``itertuples`` prepends the frame index, so the fields
    shift by one and ``r._3`` does not exist; the fallback ``r[3]`` then returns
    ``Cluster_Num`` (30) instead of NMI.  The bars overshot the 0-1 axis and were
    clipped at the top, which is why NMI looked like a constant 1.00.
    """
    df = pd.read_csv(CLUSTER_CSV)
    nmi_col = [c for c in df.columns if c.lower().startswith("nmi")][0]
    ari_col = [c for c in df.columns if c.lower().startswith("ari")][0]
    rec = []
    for _, r in df.iterrows():
        g = model_to_group(r["Model"], lookup)
        if g == "Other":
            continue
        rec.append((g, parse_mean(r[nmi_col]), parse_mean(r[ari_col])))
    cdf = pd.DataFrame(rec, columns=["group", "NMI", "ARI"])
    return cdf.groupby("group")[["NMI", "ARI"]].mean().reindex(GROUP_ORDER)


def load_knn_groups(lookup, k=5):
    df = pd.read_csv(KNN_CSV)
    df = df[df["k"] == k]
    df["group"] = [model_to_group(m, lookup) for m in df["Model"]]
    df = df[df["group"] != "Other"]
    return df.groupby("group")["Top1_mean"].mean().reindex(GROUP_ORDER)


def load_dino_drop(k=5, dataset="AID"):
    knn = {}
    df = pd.read_csv(KNN_CSV)
    df = df[(df["k"] == k) & (df["Dataset"] == dataset)]
    for r in df.itertuples():
        knn[r.Model] = r.Top1_mean
    lp = json.load(open(LP_JSON, encoding="utf-8"))["classification"]
    lp = {m: {d: v["top1_mean"] for d, v in ds.items()} for m, ds in lp.items()}
    series = ["DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-lvd1689m",
              "DINOv3-ViT-Large-sat493m"]
    label_map = {"DINOv3-ViT-Base-lvd1689m": "DINOv3-B",
                 "DINOv3-ViT-Large-lvd1689m": "DINOv3-L",
                 "DINOv3-ViT-Large-sat493m": "DINOv3-L-sat"}
    out = []
    for m in series:
        if m in knn and m in lp and dataset in lp[m]:
            kn, lv = knn[m], lp[m][dataset]
            out.append((label_map[m], kn, lv, lv - kn))
    return out


def main():
    lookup = build_group_lookup()
    clust = load_cluster_groups(lookup)
    knn_g = load_knn_groups(lookup, k=5)
    dino = load_dino_drop(k=5, dataset="AID")

    fig = plt.figure(figsize=(11.2, 3.8), constrained_layout=True)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.25], wspace=0.1)

    # ---- Left: NMI / ARI by group ----
    axL = fig.add_subplot(gs[0, 0])
    x = np.arange(len(GROUP_ORDER))
    w = 0.38
    nmi = clust["NMI"].values
    ari = clust["ARI"].values
    axL.bar(x - w/2, nmi, w, label="NMI", color="#2b6cb0", edgecolor="white", linewidth=0.4)
    axL.bar(x + w/2, ari, w, label="ARI", color="#dd6b20", edgecolor="white", linewidth=0.4)
    axL.set_xticks(x)
    axL.set_xticklabels(GROUP_ORDER, rotation=45, ha="right", fontsize=7)
    axL.set_ylabel("Score")
    axL.set_ylim(0, 1.0)
    axL.set_title("(a) Clustering NMI / ARI by Paradigm$\\times$Domain")
    axL.legend(loc="upper right", bbox_to_anchor=(1.06, 1.02), fontsize=7.5)

    # ---- Right: 2 rows (k-NN Top-1 by group ; DINOv3 drop) ----
    gsR = gs[0, 1].subgridspec(2, 1, hspace=0.1)
    axRT = fig.add_subplot(gsR[0])
    axRT.bar(x, knn_g.values, color=[GROUP_COLORS[g] for g in GROUP_ORDER],
             edgecolor="white", linewidth=0.4)
    axRT.set_xticks(x)
    axRT.set_xticklabels(GROUP_ORDER, rotation=45, ha="right", fontsize=7)
    axRT.set_ylabel("${k}$-NN Top-1 (${k}$=5, %)")
    axRT.set_ylim(0, 100)
    axRT.set_title("(b) ${k}$-NN Top-1 by group and DINOv3 ${k}$-NN-to-LP Drop")

    axRB = fig.add_subplot(gsR[1])
    labels = [d[0] for d in dino]
    knn_v = [d[1] for d in dino]
    lp_v = [d[2] for d in dino]
    drop = [d[3] for d in dino]
    xb = np.arange(len(labels))
    axRB.bar(xb - w/2, knn_v, w, label="${k}$-NN Top-1", color="#2b6cb0", edgecolor="white", linewidth=0.4)
    axRB.bar(xb + w/2, lp_v, w, label="Linear-Probe Top-1", color="#c53030", edgecolor="white", linewidth=0.4)
    for xi, dr in zip(xb, drop):
        axRB.annotate(f"{dr:+.1f}%", (xi, max(knn_v[xi], lp_v[xi]) + 1.5),
                      ha="center", fontsize=8, color="#444441")
    axRB.set_xticks(xb)
    axRB.set_xticklabels(labels, fontsize=8)
    axRB.set_ylabel("Top-1 (%)")
    axRB.set_ylim(0, 105)
    axRB.legend(loc="lower right", fontsize=7.5)

    out = os.path.join(OUTPUT, "fig6_kNN_Paradigm_Comparison.png")
    save_both(fig, out, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved:", out)
    print("DINOv3-series ${k}$-NN->LP drop (${k}$=5, AID):")
    for d in dino:
        print(f"  {d[0]:10s} kNN={d[1]:6.2f}  LP={d[2]:6.2f}  drop={d[3]:+.2f}%")


if __name__ == "__main__":
    main()
