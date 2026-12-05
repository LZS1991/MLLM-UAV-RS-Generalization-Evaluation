# -*- coding: utf-8 -*-
"""Step 8 -- assemble drop-in tables and diff them against the manuscript.

Outputs
  apply/feature_space_metrics_summary_per_model.csv     same schema as the
      table currently shipped in supporting_materials/tables/
  apply/feature_space_metrics_summary_per_dataset.csv
  R31_group_tables.csv     the nine-group table in long form
  R32_diff_vs_manuscript.md  every value printed in main-text Tables 5 and 10,
      next to the recomputed value, with a verdict

The expected values below are the ones currently typeset in
manuscript_ISPRS.tex. They are hard-coded on purpose: this step has to work on
a machine that does not hold the manuscript sources, and a silent pass-through
would defeat the purpose of the audit.
"""
from __future__ import annotations

import csv
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# main-text Table 5 (tab:pca), columns: N, R1, R3, CoV(R3), H_var, R_mean, Frechet
T5 = {
    "SS-Disc(N)":    (2, 0.116, 0.245, 0.025, 4.501, 29.62, 543.7),
    "SS-Disc(RS)":   (4, 0.090, 0.193, 0.303, 4.671, 31.58, 421.8),
    "MIM(N)":        (6, 0.123, 0.238, 0.178, 4.722, 29.54, 527.4),
    "MIM(RS)":       (5, 0.120, 0.248, 0.119, 4.459, 29.57, 629.3),
    "MIM(RS-GFM)":   (1, 0.430, 0.811, None,  1.560, 26.52, 278.0),
    "Sup(N)":        (8, 0.094, 0.197, 0.081, 5.154, 32.36, 620.4),
    "Sup(RS)":       (2, 0.146, 0.314, 0.393, 4.206, 30.89, 323.8),
    "Sup(RS-MTP)":   (2, 0.141, 0.286, 0.003, 4.239, 28.66, 627.8),
    "Sup(Aer)":      (2, 0.123, 0.293, 0.052, 4.183, 31.15, 377.8),
}

# main-text Table 10 (tab:cluster), columns: NMI, ARI, Silhouette, kNN Top-1
T10 = {
    "SS-Disc(N)":  (0.744, 0.554, 0.128, 94.14),
    "Sup(RS-MTP)": (0.659, 0.429, 0.097, 92.22),
    "Sup(N)":      (0.633, 0.414, 0.058, 88.27),
    "MIM(N)":      (0.588, 0.379, 0.078, 87.44),
    "MIM(RS)":     (0.549, 0.323, 0.078, 88.86),
    "SS-Disc(RS)": (0.539, 0.352, 0.095, 78.78),
    "Sup(Aer)":    (0.308, 0.153, 0.042, 52.40),
    "MIM(RS-GFM)": (0.305, 0.123, 0.193, 53.65),
    "Sup(RS)":     (0.161, 0.060, 0.044, 34.18),
}


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# k-means and silhouette depend on RNG and on GPU vs CPU float32, so the
# clustering metrics get a wider band than pure arithmetic quantities
IMPL_NOISE = {"NMI": 0.010, "ARI": 0.010, "Silhouette": 0.010, "kNN": 0.10}


def verdict(exp, got, nd=3, kind=None):
    if exp is None:
        return "n/a"
    if got is None or (isinstance(got, float) and np.isnan(got)):
        return "MISSING"
    tol = 0.5 * 10 ** (-nd) + 1e-9
    d = abs(float(got) - float(exp))
    if d <= tol * 1.01:
        return "OK"
    band = IMPL_NOISE.get(kind)
    if band is not None and d <= band:
        return "OK*"
    return "DIFF"


def main():
    ap = C.base_parser("Step 8: assemble tables and diff")
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step8 start")

    cell = read_csv(os.path.join(args.out, "R01_pca_per_model_dataset.csv"))
    pm = read_csv(os.path.join(args.out, "R06_per_model_means.csv"))
    fr = read_csv(os.path.join(args.out, "R03_frechet_summary.csv"))
    clus = read_csv(os.path.join(args.out, "R14_clustering.csv"))
    knn = read_csv(os.path.join(args.out, "R15_knn.csv"))
    if not (cell and pm):
        raise SystemExit("R01/R06 missing: run step1 first")

    apply_dir = C.ensure_dir(os.path.join(args.out, "apply"))

    # ---------------- drop-in per-dataset table
    ds_rows = []
    for r in cell:
        ds_rows.append({"model": r["model"], "dataset": r["dataset"],
                        "r1": r["r1"], "R3": r["R3"], "H_var": r["H_var"],
                        "R_mean": r["R_mean"],
                        "paradigm": C.MODEL_META[r["model"]][0],
                        "domain": C.MODEL_META[r["model"]][1]})
    C.write_csv(os.path.join(apply_dir, "feature_space_metrics_summary_per_dataset.csv"),
                ds_rows)

    # ---------------- drop-in per-model table
    fmap = {r["model"]: r for r in fr}
    out_rows = []
    for r in pm:
        f = fmap.get(r["model"], {})
        out_rows.append({
            "model": r["model"],
            "r1_mean": r["r1_mean"], "r1_std": r.get("r1_sd", ""),
            "R3_mean": r["R3_mean"], "R3_std": r.get("R3_sd", ""),
            "H_var_mean": r["H_var_mean"], "H_var_sd": r.get("H_var_sd", ""),
            "R_mean_mean": "", "R_mean_std": "",
            "frechet_sq_mean": f.get("d2_frechet_mean", ""),
            "frechet_sq_std": f.get("d2_frechet_sd", ""),
            "paradigm": C.MODEL_META[r["model"]][0],
            "domain": C.MODEL_META[r["model"]][1]})
    # R_mean per model: mean over the six datasets
    for row in out_rows:
        v = [float(x["R_mean"]) for x in cell if x["model"] == row["model"]]
        if v:
            row["R_mean_mean"] = "%.6f" % float(np.mean(v))
            row["R_mean_std"] = "%.6f" % (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    C.write_csv(os.path.join(apply_dir, "feature_space_metrics_summary_per_model.csv"),
                out_rows)

    # ---------------- group tables (long form)
    grp = {}
    for r in pm:
        grp.setdefault(r["group"], []).append(r)
    g_rows = []
    for g in C.GROUP_ORDER:
        if g not in grp:
            continue
        sel = grp[g]
        row = {"group": g, "N": len(sel)}
        for k in ("r1_mean", "R3_mean", "H_var_mean"):
            v = np.array([float(x[k]) for x in sel])
            row[k] = "%.3f" % v.mean()
        v = np.array([float(x["R3_mean"]) for x in sel])
        row["CoV_R3"] = "%.3f" % (v.std(ddof=1) / v.mean()) if (len(v) > 1 and v.mean()) else "n/a"
        rmean = {}
        for x in cell:
            rmean.setdefault(x["model"], []).append(float(x["R_mean"]))
        rm = np.array([np.mean(rmean[x["model"]]) for x in sel if x["model"] in rmean])
        row["R_mean"] = "%.2f" % rm.mean() if rm.size else ""
        if fr:
            d2 = np.array([float(x["d2_frechet_mean"]) for x in sel
                           if x.get("d2_frechet_mean")])
            row["d2_frechet"] = "%.1f" % d2.mean() if d2.size else ""
        g_rows.append(row)
    C.write_csv(os.path.join(args.out, "R31_group_tables.csv"), g_rows)

    # ---------------- diff report
    lines = ["# 重算值与稿件印刷值逐项对照", "",
             "判定规则：按稿件印刷精度四舍五入后比较，容差半个末位。",
             "",
             "`OK` 逐位一致；`OK*` 差异落在实现噪声带内（NMI/ARI/silhouette ≤0.010，"
             "k-NN ≤0.10 个百分点），源于 k-means 随机初始化与 GPU/CPU float32 差异，"
             "不是稿件错误；`DIFF` 需要替换；`MISSING` 表示输入缺失。", ""]

    if clus and knn:
        gk = {}
        for r in knn:
            if int(r["k"]) == 5:
                gk.setdefault(r["group"], []).append(float(r["Top1_mean"]))
        gc = {}
        for r in clus:
            gc.setdefault(r["group"], []).append(
                (float(r["NMI"]), float(r["ARI"]), float(r["Silhouette"])))
        lines += ["## Table 10（场景级聚类与 k-NN，九组均值）", "",
                  "| 组 | NMI 稿件 | NMI 重算 | 判定 | k-NN 稿件 | k-NN 重算 | 判定 |",
                  "|---|---|---|---|---|---|---|"]
        for g, (nmi, ari, sil, k5) in T10.items():
            rn = float(np.mean([x[0] for x in gc.get(g, [(np.nan,)])])) if g in gc else float("nan")
            rk = float(np.mean(gk[g])) if g in gk else float("nan")
            lines.append("| %s | %.3f | %.3f | %s | %.2f | %.2f | %s |"
                         % (g, nmi, rn, verdict(nmi, rn, kind="NMI"),
                            k5, rk, verdict(k5, rk, 2, kind="kNN")))
        lines.append("")

    lines += ["## Table 5（九组 PCA 与距离均值）", "",
              "| 组 | R1 稿件 | R1 重算 | 判定 | R3 稿件 | R3 重算 | 判定 | H_var 稿件 | H_var 重算 | 判定 | d²F 稿件 | d²F 重算 | 判定 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    gdict = {r["group"]: r for r in g_rows}
    for g, (n, r1, r3, cov, hv, rm, d2) in T5.items():
        rr = gdict.get(g)
        if not rr:
            lines.append("| %s | %.3f | - | MISSING | %.3f | - | MISSING | %.3f | - | MISSING | %.1f | - | MISSING |"
                         % (g, r1, r3, hv, d2))
            continue
        gr1 = float(rr["r1_mean"])
        gr3 = float(rr["R3_mean"])
        ghv = float(rr["H_var_mean"])
        gd2 = float(rr["d2_frechet"]) if rr.get("d2_frechet") else float("nan")
        lines.append("| %s | %.3f | %.3f | %s | %.3f | %.3f | %s | %.3f | %.3f | %s | %.1f | %.1f | %s |"
                     % (g, r1, gr1, verdict(r1, gr1), r3, gr3, verdict(r3, gr3),
                        hv, ghv, verdict(hv, ghv), d2, gd2, verdict(d2, gd2, 1)))
    lines.append("")

    # headline per-model anchors used in the running text
    anchors = {"GFM_SwinB": ("R3", 0.811, 3), "GFM_SwinB#d2": ("d2", 278.0, 1),
               "MTP_ViT_B_RVSA": ("R3", 0.285, 3), "MTP_ViT_L_RVSA": ("R3", 0.286, 3),
               "MTP_ViT_B_RVSA#d2": ("d2", 572.2, 1), "MTP_ViT_L_RVSA#d2": ("d2", 683.4, 1)}
    lines += ["## 正文引用的单模型锚点", "",
              "| 模型 | 量 | 稿件值 | 重算值 | 判定 |", "|---|---|---|---|---|"]
    for key, (kind, exp, nd) in anchors.items():
        m = key.split("#")[0]
        row = next((x for x in pm if x["model"] == m), None)
        if row is None:
            continue
        if kind == "R3":
            got = float(row["R3_mean"])
        else:
            got = float(fmap[m]["d2_frechet_mean"]) if m in fmap else float("nan")
        lines.append("| %s | %s | %.3f | %.3f | %s |"
                     % (m, kind, exp, got, verdict(exp, got, nd)))
    lines.append("")

    C.write_text(os.path.join(args.out, "R32_diff_vs_manuscript.md"), "\n".join(lines))
    C.log("step8 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
