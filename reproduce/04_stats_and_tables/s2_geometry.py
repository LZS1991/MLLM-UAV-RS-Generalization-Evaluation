# -*- coding: utf-8 -*-
"""s2: release-consistent geometry table and the dimension-normalised distance.

Two jobs.

1.  Rebuild the nine-group geometry table (main text Table 5) from the per-cell
    products of the frozen recomputation instead of from the hand-maintained
    per-model CSV, so that the table cannot drift away from the release.

2.  Recompute the dimension-normalised Fr\'echet distance for all 32 models.
    The previous draft claimed that dividing d2 by d_feat leaves GFM, MTP-L and
    MTP-B as the three largest values (2.72, 2.69, 2.63).  That sentence was
    computed on the pre-correction features; on the corrected release the
    normalised ranking is different, and the claim is withdrawn.  This script
    writes the replacement numbers.

Outputs
-------
R02_geometry_per_model.csv   32 rows, four metrics plus d2/d_feat
R02_geometry_group.csv       9 rows, the Table 5 quantities
R02_normalised_frechet.md    ranking table plus the correlation with d_feat

Run:  python s2_geometry.py
"""
from __future__ import annotations

import os

import numpy as np

import common as C
import derived as D

GROUPS = C.GROUP_ORDER


def group_table(pm):
    rows = []
    for g in GROUPS:
        sub = [r for r in pm if r["group"] == g]
        if not sub:
            continue
        R3 = np.array([r["R3_mean"] for r in sub])
        rows.append({
            "group": g,
            "N": len(sub),
            "R1": round(float(np.mean([r["r1_mean"] for r in sub])), 3),
            "R3": round(float(R3.mean()), 3),
            # the manuscript column uses the sample standard deviation
            "CoV_R3": (round(float(R3.std(ddof=1) / R3.mean()), 3)
                       if len(sub) > 1 and R3.mean() > 0 else "n/a"),
            "H_var": round(float(np.mean([r["H_var_mean"] for r in sub])), 3),
            "R_mean": round(float(np.mean([r["R_mean_mean"] for r in sub])), 2),
            "d2_Frechet": round(float(np.mean([r["frechet_sq_mean"] for r in sub])), 1),
        })
    return rows


def patch_r_mean(pm):
    """R_mean is not recomputed by the 2026-11-13 geometry pass (the archived
    R01 column is a placeholder).  Take it from the manuscript-side per-model
    table, which still carries the pre-L2 feature norm, and say so."""
    path = C.table_path("feature_space_metrics_summary_per_model.csv")
    if not os.path.isfile(path):
        return False
    tab = {r["model"]: D._f(r["R_mean_mean"]) for r in D.read_csv(path)}
    ok = False
    for r in pm:
        v = tab.get(r["model"])
        if v is not None and np.isfinite(v):
            r["R_mean_mean"] = v
            ok = True
    return ok


def main():
    C.log("s2 start")
    D.require(["R01_pca_per_model_dataset", "R03_frechet_summary"])

    pm = D.per_model_geometry()
    have_rmean = patch_r_mean(pm)
    if not have_rmean:
        C.log("  WARNING: R_mean placeholder not replaced (paper table absent)")
    for r in pm:
        r["d2_per_dim"] = r["frechet_sq_mean"] / r["d_feat"]

    C.write_csv(os.path.join(C.OUT, "R02_geometry_per_model.csv"), [
        {"model": r["model"], "group": r["group"], "family": r["family"],
         "d_feat": r["d_feat"],
         "R1": round(r["r1_mean"], 4), "R3": round(r["R3_mean"], 4),
         "H_var": round(r["H_var_mean"], 4),
         "R_mean": round(r["R_mean_mean"], 4),
         "d2_Frechet": round(r["frechet_sq_mean"], 4),
         "d2_per_dim": round(r["d2_per_dim"], 6)} for r in pm])

    gt = group_table(pm)
    C.write_csv(os.path.join(C.OUT, "R02_geometry_group.csv"), gt)

    # ---- dimension-normalised ranking -------------------------------------
    order = sorted(pm, key=lambda r: -r["d2_per_dim"])
    rank = {r["model"]: i + 1 for i, r in enumerate(order)}
    raw_order = sorted(pm, key=lambda r: -r["frechet_sq_mean"])
    raw_rank = {r["model"]: i + 1 for i, r in enumerate(raw_order)}

    d_feat = np.array([r["d_feat"] for r in pm], dtype=float)
    d2 = np.array([r["frechet_sq_mean"] for r in pm], dtype=float)
    rho_raw, p_raw = C.perm_p_spearman(d_feat, d2, n_perm=10000, seed=0)

    lines = []
    lines.append("# Dimension-normalised cross-dataset distance\n")
    lines.append("Corrected feature release; per-model means over the 15 dataset "
                 "pairs of the six image-level classification datasets.\n")
    lines.append("| rank | model | d_feat | d2 | d2/d_feat |")
    lines.append("|---|---|---|---|---|")
    for i, r in enumerate(order):
        lines.append("| %d | %s | %d | %.1f | %.4f |"
                     % (i + 1, r["model"], r["d_feat"],
                        r["frechet_sq_mean"], r["d2_per_dim"]))
    lines.append("")
    lines.append("Spearman(d_feat, d2) = %.3f (permutation p = %.3f, n = 32).\n"
                 % (rho_raw, p_raw))
    top_raw = raw_order[:3]
    top_norm = order[:3]
    lines.append("Raw d2 top three: %s.\n"
                 % ", ".join("%s (%.1f)" % (r["model"], r["frechet_sq_mean"])
                             for r in top_raw))
    lines.append("Normalised top three: %s.\n"
                 % ", ".join("%s (%.4f)" % (r["model"], r["d2_per_dim"])
                             for r in top_norm))
    lines.append("GFM: raw rank %d, normalised rank %d.\n"
                 % (raw_rank["GFM_SwinB"], rank["GFM_SwinB"]))
    lines.append("MTP-B: raw rank %d, normalised rank %d.\n"
                 % (raw_rank["MTP_ViT_B_RVSA"], rank["MTP_ViT_B_RVSA"]))
    lines.append("MTP-L: raw rank %d, normalised rank %d.\n"
                 % (raw_rank["MTP_ViT_L_RVSA"], rank["MTP_ViT_L_RVSA"]))
    nr = [r for r in pm if r["d_feat"] == 768]
    nr_rank = sorted(nr, key=lambda r: -r["frechet_sq_mean"])
    lines.append("\nWithin the %d backbones of dimension 768 the raw d2 ranking is: %s.\n"
                 % (len(nr), ", ".join("%s (%.1f)" % (r["model"], r["frechet_sq_mean"])
                                       for r in nr_rank[:6])))

    stats = {
        "spearman_dfeat_d2": rho_raw, "p_dfeat_d2": p_raw,
        "max_abs_rank_change_raw_vs_normalised": int(max(
            abs(raw_rank[m] - rank[m]) for m in raw_rank)),
        "rank_raw": raw_rank, "rank_normalised": rank,
        "gfm": {"d2": [r for r in pm if r["model"] == "GFM_SwinB"][0]["frechet_sq_mean"],
                "d2_per_dim": [r for r in pm if r["model"] == "GFM_SwinB"][0]["d2_per_dim"],
                "rank_raw": raw_rank["GFM_SwinB"],
                "rank_normalised": rank["GFM_SwinB"]},
    }
    C.write_json(os.path.join(C.OUT, "R02_normalised_frechet.json"), stats)
    C.write_text(os.path.join(C.OUT, "R02_normalised_frechet.md"), "\n".join(lines) + "\n")
    C.log("  wrote R02_geometry_per_model.csv (%d), R02_geometry_group.csv (%d)"
          % (len(pm), len(gt)))
    C.log("s2 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
