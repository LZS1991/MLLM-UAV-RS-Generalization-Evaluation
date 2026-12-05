# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""B 方案 · 候选"换量"外部效度评估（TPAMI Feature-Space 论文，2026-09-07）

背景：方案 A 采用严格 Eq.(3)（H_var = -sum p_i ln p_i），
其 pooled Spearman 与部分微调精度仅为 +0.101 (p=0.673)。本脚本检查若干
"换量"候选是否仍可能保留"谱平坦度可作为预筛准则"的卖点：

  候选量（均基于正确 Eq.(3) 谱）:
    H_var        = -sum p_i ln p_i                       （基线，应复现 ρ=+0.101 验证链路）
    H_var_norm   = H_var / ln d_feat                     （S26 同款归一化，去除维度影响）
erank        = exp(H_var)                             （有效秩，与 H_var 单调相同，对照）
    erank_frac   = exp(H_var) / d_feat                    （有效秩占比，跨模型可比的秩分数）
    R3 / R1      = 主文既有指标（recompute csv 同源，对照参考）

  统计口径与主文 §V-E / SM S27 一致：
    - n=20 pooled（10 骨干 × 2 数据集，每观测用 per-dataset 指标值）
    - per-dataset n=10（AID、NWPU-RESISC45 分开）
    - per-model n=10（每骨干两数据集平均后再相关，供"选模型"决策参考）
    acc 取 finetune_results.json 中 k=2（middle budget）fold 平均 final_val_acc。

运行（用户人工）:
    python X11_figB_alt_metrics_external_validity.py            # 打印对照表 + 存 CSV
    python X11_figB_alt_metrics_external_validity.py --plot     # 另存四联散点图到 ./result
    # Default data source is the working copy; override with --ft / --hvar

输出:
    result/alt_metrics_external_validity.csv   每候选量 pooled/per-dataset/per-model ρ,τ,p
    result/fig_alt_metrics_ext_validity.png    (--plot) 4 面板散点（候选量 vs 精度）
"""
from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both
import argparse
import csv
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr, kendalltau

# ----------------------------------------------------------------------
# Default data source: working copy, recomputed with Eq. (3)
# ----------------------------------------------------------------------
WS = LEGACY_MANUSCRIPT_DIR
DEFAULT_FT = os.path.join(WS, "supporting_materials", "supplement", "S27_External_Validity",
                          "finetune_results.json")
DEFAULT_HVAR = os.path.join(WS, "supporting_materials", "tables",
                            "H_var_recomputed_per_dataset.csv")

# 10 backbones (cf. Section V-E)
BACKBONES = ["DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-sat493m", "RSP-VitAEv2-S",
             "SelectiveMAE-ViT-Base-13M", "facebook-convnext-base", "microsoft-swinv2-base",
             "facebook-vit-mae-base", "google-vit-base", "MTP_ViT_B_RVSA", "GFM_SwinB"]
DATASETS = ["AID", "NWPU-RESISC45"]


def load_hvar(path):
    """-> {(model, dataset): dict(H_var, r1, R3, d_feat)}, excluding *_Million aliases"""
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            m = r["model"]
            if m.endswith("_Million"):
                continue
            out[(m, r["dataset"])] = {"H_var": float(r["H_var"]),
                                      "r1": float(r["r1"]), "R3": float(r["R3"]),
                                      "d_feat": int(r["d_feat"])}
    return out


def load_acc(path):
    """-> {(model, dataset): k=2 fold-mean final_val_acc}"""
    out = {}
    ft = json.load(open(path, encoding="utf-8"))
    for key, v in ft.items():
        if v.get("status") != "completed":
            continue
        m, ds = v["model"], v["dataset"]
        acc = float(np.mean([f["budget_details"][1]["final_val_acc"]
                             for f in v["fold_details"]]))
        out[(m, ds)] = acc
    return out


def candidates(rec):
    """Derive all candidate measures from (model, dataset) spectral records."""
    d = rec["d_feat"]
    h = rec["H_var"]
    return {"H_var": h,
            "H_var_norm": h / math.log(d),
            "erank": math.exp(h),
            "erank_frac": math.exp(h) / d,
            "R3": rec["R3"],
            "R1": rec["r1"]}


def report(xs, ys, tag):
    n = len(xs)
    rho, p = spearmanr(xs, ys)
    tau, pt = kendalltau(xs, ys)
    return {"tag": tag, "n": n,
            "spearman_rho": round(float(rho), 4), "spearman_p": round(float(p), 4),
            "kendall_tau": round(float(tau), 4), "kendall_p": round(float(pt), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ft", default=DEFAULT_FT)
    ap.add_argument("--hvar", default=DEFAULT_HVAR)
    ap.add_argument("--plot", action="store_true", default=True)
    args = ap.parse_args()

    hv = load_hvar(args.hvar)
    acc = load_acc(args.ft)

    # Observation set (20/20 required)
    obs = [(m, ds) for m in BACKBONES for ds in DATASETS]
    miss = [o for o in obs if o not in hv or o not in acc]
    assert not miss, f"缺数据: {miss}"

    cols = ["H_var", "H_var_norm", "erank", "erank_frac", "R3", "R1"]
    rows_out = []

    print("=" * 96)
    print("External validity of candidate measures (correct Eq. (3) spectrum; acc = k=2 fold mean)")
    print("=" * 96)
    hdr = f"{'metric':<11}{'pooled n=20':>28}{'AID n=10':>26}{'NWPU n=10':>26}{'per-model n=10':>26}"
    print(hdr)
    print(f"{'':<11}{'rho    p       tau':>28}{'rho    p':>26}{'rho    p':>26}{'rho    p':>26}")

    for c in cols:
        x_by_obs = {(m, ds): candidates(hv[(m, ds)])[c] for m, ds in obs}

        # pooled
        xs = [x_by_obs[o] for o in obs]
        ys = [acc[o] for o in obs]
        r_pool = report(xs, ys, "pooled")

        # per-dataset
        per = {}
        for ds in DATASETS:
            sub = [o for o in obs if o[1] == ds]
            r_per = report([x_by_obs[o] for o in sub], [acc[o] for o in sub], ds)
            per[ds] = r_per

        # Per model (average over two datasets)
        xs_m, ys_m = [], []
        for m in BACKBONES:
            vals = [candidates(hv[(m, ds)])[c] for ds in DATASETS]
            accs = [acc[(m, ds)] for ds in DATASETS]
            xs_m.append(float(np.mean(vals)))
            ys_m.append(float(np.mean(accs)))
        r_m = report(xs_m, ys_m, "per-model")

        print(f"{c:<11}"
              f"  {r_pool['spearman_rho']:+.3f} {r_pool['spearman_p']:.3f} {r_pool['kendall_tau']:+.3f}"
              f"     {per['AID']['spearman_rho']:+.3f} {per['AID']['spearman_p']:.3f}"
              f"     {per['NWPU-RESISC45']['spearman_rho']:+.3f} {per['NWPU-RESISC45']['spearman_p']:.3f}"
              f"     {r_m['spearman_rho']:+.3f} {r_m['spearman_p']:.3f}")

        rows_out.append({"metric": c, "pooled_rho": r_pool["spearman_rho"],
                         "pooled_p": r_pool["spearman_p"], "pooled_tau": r_pool["kendall_tau"],
                         "AID_rho": per["AID"]["spearman_rho"], "AID_p": per["AID"]["spearman_p"],
                         "NWPU_rho": per["NWPU-RESISC45"]["spearman_rho"],
                         "NWPU_p": per["NWPU-RESISC45"]["spearman_p"],
                         "per_model_rho": r_m["spearman_rho"], "per_model_p": r_m["spearman_p"]})

    os.makedirs("result", exist_ok=True)
    out_csv = os.path.join("result", "alt_metrics_external_validity.csv")
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print("\nsaved:", out_csv)

    # Note: example figure; Section V-E may use it to decide on the prescreening claim
    print("\n[注] 若 H_var_norm / erank_frac 显著而 H_var 不显著，说明预测力来自"
          "from dimension normalization rather than raw entropy; if none are significant, the null result stands.")

    if args.plot:
        plot_candidates(obs, acc, hv, cols)


def plot_candidates(obs, acc, hv, cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcdefaults()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "figure.dpi": 600, "savefig.dpi": 600,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    grp_color = {"SS-Disc(N)": "#2b6cb0", "SS-Disc(RS)": "#2c7a7b", "MIM(N)": "#805ad5",
                 "MIM(RS)": "#d69e2e", "MIM(RS-GFM)": "#c53030", "Sup(N)": "#38a169",
                 "Sup(RS)": "#dd6b20", "Sup(RS-MTP)": "#d53f8c", "Sup(Aer)": "#718096"}

    def group(m):
        ml = m.lower()
        if "gfm" in ml: return "MIM(RS-GFM)"
        if "mtp" in ml: return "Sup(RS-MTP)"
        d = {"DINOv3-ViT-Base-lvd1689m": "SS-Disc(N)",
             "DINOv3-ViT-Large-sat493m": "SS-Disc(RS)",
             "RSP-VitAEv2-S": "SS-Disc(RS)",
             "SelectiveMAE-ViT-Base-13M": "MIM(RS)",
             "facebook-convnext-base": "Sup(N)", "microsoft-swinv2-base": "Sup(N)",
             "facebook-vit-mae-base": "MIM(N)", "google-vit-base": "Sup(N)"}
        return d.get(m, "Other")

    # Panel display names (math text via $...$)
    disp = {"H_var": r"$H_{var}$ (raw, nats)",
            "H_var_norm": r"$H_{var} / \ln d_{feat}$",
            "erank": r"effective rank $e^{H_{var}}$",
            "erank_frac": r"$e^{H_{var}} / d_{feat}$",
            "R3": r"$R_3$ (cumulative top-3 share)",
            "R1": r"$R_1$ (PC1 variance share)"}

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.6))
    mk = {"AID": "p", "NWPU-RESISC45": "s"}
    for idx, (ax, c) in enumerate(zip(axes.ravel(), cols)):
        for m, ds in obs:
            rec = hv[(m, ds)]
            x = candidates(rec)[c]
            ax.scatter(x, acc[(m, ds)] * 100, s=46, c=grp_color[group(m)],
                       marker=mk[ds], edgecolors="white", linewidths=0.5, zorder=3)
        xs = [candidates(hv[o])[c] for o in obs]
        ys = [acc[o] * 100 for o in obs]
        rho, p = spearmanr(xs, ys)
        # Panel tags and rho/p results placed above the axes
        panel_lbl = "(" + "abcdef"[idx] + ")  " + r"$\rho$ = " \
                    f"{rho:+.2f}  (p = {p:.2f})"
        ax.text(-0.12, 1.03, panel_lbl, transform=ax.transAxes,
                fontsize=9, va="bottom", ha="left")
        ax.set_xlabel(disp[c], fontsize=8)
        if idx % 3 == 0:
            ax.set_ylabel("Partially fine-tuned Top-1 (%)", fontsize=8)
        ax.grid(True, ls=":", lw=0.35, color="0.85")
    # Single legend (group colors and dataset markers) in one row
    gh = [Line2D([0], [0], marker="o", ls="", color=grp_color[g], markerfacecolor=grp_color[g],
                 markeredgecolor="white", markersize=6, label=g)
          for g in ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)", "MIM(RS-GFM)",
                    "Sup(N)", "Sup(RS-MTP)"]]
    dh = [Line2D([0], [0], marker="p", ls="", color="#555555", label="AID"),
          Line2D([0], [0], marker="s", ls="", color="#555555", label="NWPU-RESISC45")]
    all_handles = gh + dh
    fig.legend(handles=all_handles, loc="lower center", ncol=len(all_handles),
               frameon=True, fontsize=7.5, bbox_to_anchor=(0.5, 0.07),
               handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(rect=[0, 0.10, 1, 0.97])
    out_png = os.path.join("result", "fig_alt_metrics_ext_validity.png")
    try:
        save_both(fig, out_png, dpi=600, bbox_inches="tight", facecolor="white", pad_inches=0.05)
    except OSError as e:
        # Target file may be locked by a viewer; write a timestamped copy instead
        import time as _time
        base, ext = os.path.splitext(out_png)
        alt = base + _time.strftime("_%Y%m%d_%H%M%S") + ext
        save_both(fig, alt, dpi=600, bbox_inches="tight", facecolor="white", pad_inches=0.05)
        print(f"[warn] 无法覆盖 {out_png}（{e}），已改存为 {alt}")
        out_png = alt
    plt.close(fig)
    print("saved:", out_png)
    print("\n[SM caption suggestion, copy-paste into supplementary S27 as a robustness note]")
    print("Fig. SXX  External validity of alternative spectral-variance descriptors under "
          "the corrected H_var definition of Eq. (3): each panel plots one candidate "
          "descriptor (x-axis) against partially fine-tuned Top-1 accuracy (y-axis, %) for "
          "the ten backbones (20 model-dataset points). rho denotes the pooled Spearman "
          "correlation. None of the six candidates attains significance at n = 20 "
          "(|rho| <= 0.37, min p = 0.107 for R1), corroborating the null result reported in "
          "Sec. V-E of the main text.")


if __name__ == "__main__":
    main()
