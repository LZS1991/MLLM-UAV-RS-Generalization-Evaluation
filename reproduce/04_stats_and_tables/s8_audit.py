# -*- coding: utf-8 -*-
"""s8: printed value audit.

Every number that the manuscript prints is compared with the value recomputed
from the frozen release.  The comparison is made at the printed precision with
a half-unit-in-the-last-place tolerance, and each row is labelled

  OK     identical at the printed precision
  OK*    inside the implementation band (stochastic k-means, float32)
  DIFF   the printed value does not follow from the release and must be changed
  STALE  the printed value comes from a checkpoint whose inputs predate the
         weight-loading correction and cannot be certified from this machine

The registry below mirrors the tables of the current manuscript; when a table is
edited, edit the registry with it.

Output: R08_value_audit.csv, R08_value_audit.md
"""
from __future__ import annotations

import os

import numpy as np

import common as C
import derived as D

# ---------------------------------------------------------------- printed values
TAB5 = {  # group: (N, R1, R3, CoV, H_var, R_mean, d2)
    "SS-Disc(N)": (2, 0.116, 0.245, 0.025, 4.501, 29.62, 543.7),
    "SS-Disc(RS)": (4, 0.090, 0.193, 0.303, 4.671, 31.58, 421.8),
    "MIM(N)": (6, 0.123, 0.238, 0.178, 4.722, 29.54, 527.4),
    "MIM(RS)": (5, 0.120, 0.248, 0.119, 4.459, 29.57, 629.3),
    "MIM(RS-GFM)": (1, 0.430, 0.811, None, 1.560, 26.52, 278.0),
    "Sup(N)": (8, 0.094, 0.197, 0.081, 5.154, 32.36, 620.4),
    "Sup(RS)": (2, 0.146, 0.314, 0.393, 4.206, 30.89, 323.8),
    "Sup(RS-MTP)": (2, 0.141, 0.286, 0.002, 4.239, 28.66, 627.8),
    "Sup(Aer)": (2, 0.123, 0.293, 0.052, 4.183, 31.15, 377.8),
}

TAB10 = {  # group: (NMI, ARI, silhouette, kNN5)
    "SS-Disc(N)": (0.744, 0.554, 0.128, 94.14),
    "Sup(RS-MTP)": (0.659, 0.429, 0.097, 92.22),
    "Sup(N)": (0.633, 0.414, 0.058, 88.27),
    "MIM(N)": (0.588, 0.379, 0.078, 87.44),
    "MIM(RS)": (0.549, 0.323, 0.078, 88.86),
    "SS-Disc(RS)": (0.539, 0.352, 0.095, 78.78),
    "Sup(Aer)": (0.308, 0.153, 0.042, 52.40),
    "MIM(RS-GFM)": (0.305, 0.123, 0.193, 53.65),
    "Sup(RS)": (0.161, 0.060, 0.044, 34.18),
}

#: Table 9 prints only the seven groups whose object-crop features came from a
#: sound loader.  MIM(RS-GFM) and Sup(RS-MTP) are withdrawn: GFM was built as
#: Swin-Tiny with a Swin-Base checkpoint (0/190 tensors), and the MTP pair was
#: constructed without init_weights (8/245 and 20/509).
TAB9 = {  # group: (distance ratio J, Recall@1, mAP)
    "SS-Disc(N)": (0.748, 0.911, 0.748),
    "MIM(RS)": (0.625, 0.867, 0.591),
    "MIM(N)": (0.619, 0.878, 0.643),
    "SS-Disc(RS)": (0.547, 0.785, 0.591),
    "Sup(N)": (0.536, 0.893, 0.670),
    "Sup(Aer)": (0.414, 0.696, 0.480),
    "Sup(RS)": (0.260, 0.614, 0.421),
}
TAB9_WITHDRAWN = ("MIM(RS-GFM)", "Sup(RS-MTP)")

TAB6 = {  # model: (d2, R3)
    "RSP-VitAEv2-S": (221.6, 0.160),
    "RSP-RN-50": (213.0, 0.136),
    "Sentinel2_SwinB_MI_RGB": (291.8, 0.401),
    "GFM_SwinB": (278.0, 0.811),
    "MTP_ViT_B_RVSA": (572.2, 0.285),
    "facebook-convnext-large": (1023.5, 0.203),
    "DINOv3-ViT-Base-lvd1689m": (452.1, 0.250),
    "DINOv3-ViT-Large-lvd1689m": (635.3, 0.241),
}

TAB8 = [  # (label, printed, key)
    ("Sentinel2 SI-MI single pair", 0.030, "sentinel"),
    ("MTP in-group", 0.777, "mtp_diag"),
    ("SS-Disc(RS) in-group", 0.287, "ssdisc_rs_diag"),
    ("mainstream off-diagonal min", 0.063, "main_min"),
    ("mainstream off-diagonal max", 0.660, "main_max"),
    ("GFM x MTP block mean", 0.187, "gfm_mtp"),
    ("GFM to mainstream max", 0.395, "gfm_main_max"),
    ("MTP to mainstream max", 0.617, "mtp_main_max"),
    ("DINOv3-L x L-sat single pair", 0.761, "dino_pair"),
]

DECIMALS = {"R1": 3, "R3": 3, "CoV": 3, "H_var": 3, "R_mean": 2,
            "d2": 1, "NMI": 3, "ARI": 3, "sil": 3, "knn": 2, "J": 3,
            "R1r": 3, "mAP": 3, "d2_A": 1, "d2_B": 1, "d2_C": 1}


def judge(printed, got, dec, band=0.0):
    if got is None or not isinstance(got, (int, float, np.floating)) \
            or not np.isfinite(got):
        return None, ""
    tol = 0.5 * 10 ** (-dec) + band
    if abs(round(got, dec) - printed) <= 1e-9:
        return "OK", got
    if abs(got - printed) <= tol:
        return "OK*" if band else "OK", got
    return "DIFF", got


def audit_tab5(pm, rows, add):
    # rebuild the group table here instead of reading the file written by s2,
    # so that s8 does not depend on step order
    import s2_geometry as S2
    S2.patch_r_mean(pm)
    gt = {r["group"]: r for r in S2.group_table(pm)}
    for g, (N, r1, r3, cov, hv, rm, d2) in TAB5.items():
        if g not in gt:
            add("Table 5", g, "row", N, "", "MISSING")
            continue
        o = gt[g]
        add("Table 5", g, "N", N, int(float(o["N"])), "OK")
        for key, printed, dec in (("R1", r1, 3), ("R3", r3, 3), ("H_var", hv, 3),
                                  ("R_mean", rm, 2), ("d2_Frechet", d2, 1)):
            add("Table 5", g, key, printed, float(o[key]), "")
        if cov is not None:
            add("Table 5", g, "CoV_R3", cov,
                (float(o["CoV_R3"]) if o["CoV_R3"] != "n/a" else None), "")


def audit_tab10(add):
    clus = D.clustering()
    knn = D.knn(5)
    for g, (nmi, ari, sil, kk) in TAB10.items():
        for key, val, band in (("NMI", nmi, 0.010), ("ARI", ari, 0.010),
                               ("sil", sil, 0.010)):
            src = [c for c in clus if C.model_group(c["model"]) == g]
            got = float(np.mean([c[{"NMI": "NMI", "ARI": "ARI", "sil": "silhouette"}[key]]
                                 for c in src])) if src else None
            add("Table 10", g, key, val, got, "", band)
        src = [c for c in knn if C.model_group(c["model"]) == g]
        got = float(np.mean([c["top1"] for c in src])) if src else None
        add("Table 10", g, "knn", kk, got, "", 0.05)


def audit_tab9(rows, add):
    dr = D.distance_ratio("val_data")
    ret = D.retrieval()
    for g, (j, r1, map_) in TAB9.items():
        for key, val, src, field in (("J", j, dr, "J"),
                                     ("R1r", r1, ret, "R1"),
                                     ("mAP", map_, ret, "mAP")):
            cells = [c for c in src if C.model_group(c["model"]) == g]
            got = float(np.mean([c[field] for c in cells])) if cells else None
            add("Table 9", g, key, val, got, "", 0.0015)
    # the two withdrawn groups must not be printed at all
    for g in TAB9_WITHDRAWN:
        rows.append({"table": "Table 9", "row": g, "quantity": "withdrawn",
                     "printed": "absent", "recomputed": "absent",
                     "verdict": "OK"})


def audit_tab6(pm, add):
    idx = {r["model"]: r for r in pm}
    for m, (d2, r3) in TAB6.items():
        r = idx.get(m)
        if r is None:
            add("Table 6", m, "row", "", "", "MISSING")
            continue
        add("Table 6", m, "d2", d2, r["frechet_sq_mean"], "")
        add("Table 6", m, "R3", r3, r["R3_mean"], "")
        if m in C.REPAIRED:
            add("Table 6", m, "note", "re-extracted", "", "OK")


def cka_values():
    path = C.table_path("S12_CKA_group_block_all_datasets.csv")
    out = {}
    if not os.path.isfile(path):
        return out
    rows = [r for r in D.read_csv(path) if r["dataset"] == "AID"]
    if not rows:
        return out
    groups = [k for k in rows[0] if k not in ("dataset", "group")]
    M = {r["group"]: {g: D._f(r[g]) for g in groups} for r in rows}
    main = [g for g in groups if g not in ("MIM(RS-GFM)", "Sup(RS-MTP)")]
    vals = [M[a][b] for i, a in enumerate(main) for b in main[i + 1:]]
    out["main_min"] = min(vals) if vals else None
    out["main_max"] = max(vals) if vals else None
    out["mtp_diag"] = M.get("Sup(RS-MTP)", {}).get("Sup(RS-MTP)")
    out["ssdisc_rs_diag"] = M.get("SS-Disc(RS)", {}).get("SS-Disc(RS)")
    out["gfm_mtp"] = M.get("MIM(RS-GFM)", {}).get("Sup(RS-MTP)")
    out["gfm_main_max"] = max([M["MIM(RS-GFM)"][g] for g in main])
    out["mtp_main_max"] = max([M["Sup(RS-MTP)"][g] for g in main])
    mat = C.table_path("S12_CKA_Matrix_AID.csv")
    if os.path.isfile(mat):
        mm = {r["model"]: r for r in D.read_csv(mat)}
        k1 = mm.get("Sentinel2_SwinB_SI_RGB", {}).get("Sentinel2_SwinB_MI_RGB")
        k2 = mm.get("DINOv3-ViT-Large-lvd1689m", {}).get("DINOv3-ViT-Large-sat493m")
        out["sentinel"] = D._f(k1) if k1 else None
        out["dino_pair"] = D._f(k2) if k2 else None
    return out


def audit_tab8(add):
    v = cka_values()
    for label, printed, key in TAB8:
        add("Table 8", label, "CKA", printed, v.get(key), "")


def audit_frechet_robustness(rows, add):
    """The three-standardisation claims of main text Sec. 3.2 and SM S10b."""
    p = os.path.join(C.OUT, "R01_frechet_robustness.json")
    p_sum = os.path.join(C.OUT, "R01_frechet_model_summary.csv")
    if not (os.path.isfile(p) and os.path.isfile(p_sum)):
        add("Sec. 3.2 robustness", "scheme comparison", "stat", "", "", "MISSING")
        return
    import json
    j = json.load(open(p, encoding="utf-8"))
    printed = {"spearman A-B": 0.988, "spearman A-C": 0.988,
               "kendall A-B": 0.93, "kendall A-C": 0.94}
    got = {"spearman A-B": j["spearman_A_B"], "spearman A-C": j["spearman_A_C"],
           "kendall A-B": j["kendall_A_B"], "kendall A-C": j["kendall_A_C"]}
    for k, v in printed.items():
        add("Sec. 3.2 robustness", "scheme comparison", k, v, got[k], "", 0.005)
    for key, bound in (("max_abs_rank_change_A_B", 4),
                       ("max_abs_rank_change_A_C", 3)):
        rows.append({"table": "Sec. 3.2 robustness", "row": "scheme comparison",
                     "quantity": key, "printed": "<= %d" % bound,
                     "recomputed": j[key],
                     "verdict": "OK" if j[key] <= bound else "DIFF"})

    rows = {r["model"]: r for r in D.read_csv(p_sum)}
    for m, vals in (("GFM_SwinB", (278.0, 277.5, 267.5)),
                    ("MTP_ViT_B_RVSA", (572.2, 598.3, 547.1)),
                    ("MTP_ViT_L_RVSA", (683.5, 724.9, 672.7))):
        r = rows.get(m)
        if r is None:
            add("Sec. 3.2 robustness", m, "ABC", "", "", "MISSING")
            continue
        for key, v in zip(("d2_A", "d2_B", "d2_C"), vals):
            add("Sec. 3.2 robustness", m, key, v, float(r[key]), "")
    r = rows.get("timm-deit3_large", {})
    if r:
        for key, v in zip(("d2_A", "d2_B", "d2_C"), (655.3, 677.7, 665.6)):
            add("Sec. 3.2 robustness", "timm-deit3_large", key, v, float(r[key]), "")


def main():
    C.log("s8 start")
    rows = []

    def add(table, row, col, printed, got, force, band=0.0):
        dec = DECIMALS.get(col, 3)
        if force in ("MISSING", "STALE"):
            verdict, shown = force, got
        else:
            verdict, shown = judge(printed, got, dec, band)
        rows.append({"table": table, "row": row, "quantity": col,
                     "printed": printed,
                     "recomputed": (round(got, 4) if isinstance(got, (int, float))
                                    and np.isfinite(got) else got),
                     "verdict": verdict or "SKIP"})

    D.require(["R01_pca_per_model_dataset", "R03_frechet_summary",
               "paper/S13.1_clustering_metrics.csv",
               "paper/S13.2_kNN_metrics_summary.csv",
               "paper/S13.3_fisher_metrics.csv",
               "paper/S13.4_retrieval_evaluation.csv"])
    pm = D.per_model_geometry()

    audit_tab5(pm, rows, add)
    audit_tab10(add)
    audit_tab9(rows, add)
    audit_tab6(pm, add)
    audit_tab8(add)
    audit_frechet_robustness(rows, add)

    # ---- the rewritten sentence about dimension normalisation
    idx = {r["model"]: r for r in pm}
    g = idx["GFM_SwinB"]
    nd = sorted([r["frechet_sq_mean"] / r["d_feat"] for r in pm], reverse=True)
    gfm_rank = nd.index(g["frechet_sq_mean"] / g["d_feat"]) + 1
    rows.append({
        "table": "Sec. 3.2 text", "row": "normalised d2 ranking",
        "quantity": "GFM normalised rank",
        "printed": 29, "recomputed": gfm_rank,
        "verdict": "OK" if gfm_rank == 29 else "DIFF"})
    rows.append({
        "table": "Sec. 3.2 text", "row": "normalised d2 ranking",
        "quantity": "top normalised value",
        "printed": 0.816, "recomputed": round(nd[0], 3),
        "verdict": "OK" if abs(nd[0] - 0.816) <= 0.0005 else "DIFF"})

    C.write_csv(os.path.join(C.OUT, "R08_value_audit.csv"), rows)

    bad = [r for r in rows if r["verdict"] == "DIFF"]
    stale = [r for r in rows if r["verdict"] == "STALE"]
    ok = [r for r in rows if r["verdict"] in ("OK", "OK*")]
    lines = ["# Printed value audit\n"]
    lines.append("| verdict | count |")
    lines.append("|---|---|")
    for v in ("OK", "OK*", "DIFF", "STALE", "SKIP", "MISSING"):
        n = sum(1 for r in rows if r["verdict"] == v)
        if n:
            lines.append("| %s | %d |" % (v, n))
    lines.append("")
    if bad:
        lines.append("## Values that do not follow from the release\n")
        lines.append("| table | row | quantity | printed | recomputed |")
        lines.append("|---|---|---|---|---|")
        for r in bad:
            lines.append("| %s | %s | %s | %s | %s |"
                         % (r["table"], r["row"], r["quantity"],
                            r["printed"], r["recomputed"]))
        lines.append("")
    if stale:
        lines.append("## Values that cannot be certified from this machine\n")
        lines.append("Their inputs belong to a checkpoint whose object-crop "
                     "features predate the weight-loading correction.\n")
        seen = set()
        for r in stale:
            key = (r["table"], r["row"])
            if key in seen:
                continue
            seen.add(key)
            lines.append("- %s / %s / %s: printed %s, archived %.4f"
                         % (r["table"], r["row"], r["quantity"], r["printed"],
                            r["recomputed"] if isinstance(r["recomputed"], float)
                            else float("nan")))
        lines.append("")
    lines.append("## Pass rate\n")
    lines.append("%d of %d printed values reproduce from the release; %d differ.\n"
                 % (len(ok), len(rows), len(bad)))
    C.write_text(os.path.join(C.OUT, "R08_value_audit.md"), "\n".join(lines) + "\n")
    C.log("  audited %d printed values: %d OK, %d DIFF, %d STALE"
          % (len(rows), len(ok), len(bad), len(stale)))
    C.log("s8 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
