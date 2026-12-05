# -*- coding: utf-8 -*-
"""s4: the model-level association table that the downstream-ordering claim needs.

The abstract states that no single geometric descriptor reproduces the ordering
of the downstream scores.  That sentence needs a direct test, not an inference
from the correlation matrix of the geometric metrics among themselves.  This
script builds the test:

  geometry block  R1, R3, H_var, d2_Frechet   (per-model means, 6 cls datasets)
  scene block     NMI, k-NN Top-1 (k=5), silhouette
  object block    distance ratio J, retrieval Recall@1, retrieval mAP
                  (per-model means, 6 detection datasets, val split)

Scene and object scores are analysed in two separate blocks and are never
pooled, because they come from different datasets, different sampling units and
different tasks.

For each geometry x score pair the script reports Spearman rho, Kendall tau,
a 95% interval from a family-block bootstrap, a permutation p-value and a
Benjamini-Hochberg q-value over the 12 pairs of the block.  It also reports the
within-dataset Spearman for every dataset separately, so that the spread across
benchmarks is visible rather than hidden in the pooled value.

Outputs: R04_model_level_table.csv, R04_association.csv, R04_association.md
"""
from __future__ import annotations

import os

import numpy as np

import common as C
import derived as D

GEOM = [("r1_mean", "R1"), ("R3_mean", "R3"),
        ("H_var_mean", "H_var"), ("frechet_sq_mean", "d2_Frechet")]
SCENE = [("NMI", "NMI"), ("kNN5", "kNN Top-1 (k=5)"), ("silhouette", "Silhouette")]
OBJECT = [("J", "Distance ratio J"), ("R1r", "Recall@1"), ("mAP", "mAP")]


def build():
    pm = D.per_model_geometry()
    pm = [dict(r) for r in pm]

    clus = D.clustering()
    knn = D.knn(5)
    dr = D.distance_ratio("val_data")
    ret = D.retrieval()

    for r in pm:
        m = r["model"]
        r["NMI"] = float(np.mean([c["NMI"] for c in clus if c["model"] == m])) \
            if any(c["model"] == m for c in clus) else float("nan")
        r["silhouette"] = float(np.mean([c["silhouette"] for c in clus
                                         if c["model"] == m])) \
            if any(c["model"] == m for c in clus) else float("nan")
        r["kNN5"] = float(np.mean([c["top1"] for c in knn if c["model"] == m])) \
            if any(c["model"] == m for c in knn) else float("nan")
        r["J"] = float(np.mean([c["J"] for c in dr if c["model"] == m])) \
            if any(c["model"] == m for c in dr) else float("nan")
        r["R1r"] = float(np.mean([c["R1"] for c in ret if c["model"] == m])) \
            if any(c["model"] == m for c in ret) else float("nan")
        r["mAP"] = float(np.mean([c["mAP"] for c in ret if c["model"] == m])) \
            if any(c["model"] == m for c in ret) else float("nan")
    return pm


def block(pm, pm_ds, scores, block_name):
    rows = []
    for gkey, glabel in GEOM:
        for skey, slabel in scores:
            pairs = [(r[gkey], r[skey], r["family"], r["model"])
                     for r in pm if np.isfinite(r[gkey]) and np.isfinite(r[skey])]
            if len(pairs) < 10:
                continue
            x = [p[0] for p in pairs]
            y = [p[1] for p in pairs]
            fam = [p[2] for p in pairs]
            rho, p = C.perm_p_spearman(x, y, n_perm=10000, seed=0)
            tau = C.kendall(x, y)
            lo, hi, nb = D.bootstrap_spearman(x, y, fam, n_boot=5000, seed=0)
            # within-dataset spread
            by_ds = {}
            for r in pm_ds:
                if np.isfinite(r[gkey]) and np.isfinite(r[skey]):
                    by_ds.setdefault(r["dataset_key"], []).append((r[gkey], r[skey]))
            inner = []
            for ds_, v in by_ds.items():
                if len(v) < 10:
                    continue
                rr, _ = C.perm_p_spearman([a for a, _ in v], [b for _, b in v],
                                          n_perm=1000, seed=0)
                if np.isfinite(rr):
                    inner.append(rr)
            rows.append({
                "block": block_name, "geometry": glabel, "score": slabel,
                "n_models": len(pairs),
                "spearman_rho": round(rho, 3),
                "kendall_tau": round(tau, 3),
                "p_perm": p,
                "ci_lo": round(lo, 3) if np.isfinite(lo) else "",
                "ci_hi": round(hi, 3) if np.isfinite(hi) else "",
                "n_boot_valid": nb,
                "rho_inner_min": round(min(inner), 3) if inner else "",
                "rho_inner_max": round(max(inner), 3) if inner else "",
                "n_inner_datasets": len(inner),
                "sign_consistent_across_datasets":
                    ("yes" if inner and all(np.sign(v) == np.sign(rho) for v in inner)
                     else ("no" if inner else "")),
            })
    q = C.bh_fdr([r["p_perm"] for r in rows])
    for r, qq in zip(rows, q):
        r["q_bh"] = round(float(qq), 4)
        r["significant_bh"] = "yes" if qq < 0.05 else "no"
    return rows


def main():
    C.log("s4 start")
    D.require(["R01_pca_per_model_dataset", "R03_frechet_summary",
               "paper/S13.1_clustering_metrics.csv",
               "paper/S13.2_kNN_metrics_summary.csv",
               "paper/S13.3_fisher_metrics.csv",
               "paper/S13.4_retrieval_evaluation.csv"])
    pm = build()

    # per-dataset lookup used only for the inner-Spearman spread
    clus = D.clustering()
    ds_of = {}
    for c in clus:
        ds_of.setdefault(c["model"], []).append(c["dataset"])

    keys = ["model", "group", "family", "d_feat",
            "r1_mean", "R3_mean", "H_var_mean", "frechet_sq_mean",
            "NMI", "kNN5", "silhouette", "J", "R1r", "mAP"]
    C.write_csv(os.path.join(C.OUT, "R04_model_level_table.csv"),
                [{k: (round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, ""))
                  for k in keys} for r in pm])
    C.log("  model-level table: %d rows" % len(pm))

    # within-dataset replication for the scene block
    clus = D.clustering()
    knn5 = D.knn(5)
    pm_ds = []
    for r in pm:
        for src in [c for c in clus if c["model"] == r["model"]]:
            row = dict(r)
            row["dataset_key"] = src["dataset"]
            row["NMI"] = src["NMI"]
            row["silhouette"] = src["silhouette"]
            kk = [c for c in knn5 if c["model"] == r["model"]
                  and c["dataset"] == src["dataset"]]
            row["kNN5"] = kk[0]["top1"] if kk else float("nan")
            pm_ds.append(row)

    # within-dataset replication for the object block
    dr = D.distance_ratio("val_data")
    ret = D.retrieval()
    pm_ds_obj = []
    for r in pm:
        dsets = {c["dataset"] for c in dr if c["model"] == r["model"]} | \
                {c["dataset"] for c in ret if c["model"] == r["model"]}
        for ds_ in dsets:
            row = dict(r)
            row["dataset_key"] = ds_
            jj = [c["J"] for c in dr if c["model"] == r["model"] and c["dataset"] == ds_]
            rr = [c for c in ret if c["model"] == r["model"] and c["dataset"] == ds_]
            row["J"] = jj[0] if jj else float("nan")
            row["R1r"] = rr[0]["R1"] if rr else float("nan")
            row["mAP"] = rr[0]["mAP"] if rr else float("nan")
            pm_ds_obj.append(row)

    rs = block(pm, pm_ds, SCENE, "scene")
    ro = block(pm, pm_ds_obj, OBJECT, "object")
    rows = rs + ro
    C.write_csv(os.path.join(C.OUT, "R04_association.csv"), rows)
    C.log("  association rows: %d" % len(rows))

    lines = ["# Model-level association between geometry and task scores\n"]
    lines.append("n = 32 backbones. Scene and object blocks are separate: different "
                 "datasets, different sampling units, different tasks. Intervals are "
                 "family-block bootstrap 95% intervals; p is a permutation p-value; "
                 "q is Benjamini-Hochberg within the 12 pairs of the block.\n")
    for nm, rr in (("Scene level (6 classification datasets)", rs),
                   ("Object level (6 detection datasets)", ro)):
        lines.append("## %s\n" % nm)
        lines.append("| geometry | score | rho | tau | p | q(BH) | 95% CI | inner rho range | sign consistent |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in rr:
            lines.append("| %s | %s | %.3f | %.3f | %.4f | %.4f | [%s, %s] | %s to %s | %s |"
                         % (r["geometry"], r["score"], r["spearman_rho"],
                            r["kendall_tau"], r["p_perm"], r["q_bh"],
                            r["ci_lo"], r["ci_hi"],
                            r["rho_inner_min"], r["rho_inner_max"],
                            r["sign_consistent_across_datasets"]))
        lines.append("")

    # headline: how many pairs survive BH, and the best single descriptor
    surv = [r for r in rows if r["significant_bh"] == "yes"]
    lines.append("## Reading\n")
    lines.append("Of %d geometry-score pairs, %d survive BH-FDR at q < 0.05.\n"
                 % (len(rows), len(surv)))
    if surv:
        best = max(surv, key=lambda r: abs(r["spearman_rho"]))
        lines.append("Strongest surviving pair: %s vs %s, rho = %.3f "
                     "(q = %.4f), inner-dataset range %s to %s.\n"
                     % (best["geometry"], best["score"], best["spearman_rho"],
                        best["q_bh"], best["rho_inner_min"], best["rho_inner_max"]))
        per_geom = {}
        for r in surv:
            per_geom.setdefault(r["geometry"], []).append(r)
        lines.append("Geometry descriptors with at least one surviving pair: %s.\n"
                     % ", ".join(sorted(per_geom)))
    else:
        lines.append("No pair survives the correction, so no single geometric "
                     "descriptor reproduces the task ordering in this collection.\n")
    C.write_text(os.path.join(C.OUT, "R04_association.md"), "\n".join(lines) + "\n")
    C.log("s4 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
