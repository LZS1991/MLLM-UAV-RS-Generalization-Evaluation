# -*- coding: utf-8 -*-
"""s7: put the CKA definition beyond doubt and retire the cross-dataset variant.

Three things are checked or produced.

1.  Definition check.  The manuscript writes ``X~ is the row-centered matrix``,
    which reads as centering each sample vector across its own feature
    dimensions.  The linear CKA of Kornblith et al. centres across the *sample*
    dimension, ``X~ = H_N X`` with ``H_N = I - 1_N 1_N^T / N``.  This script
    evaluates both operators on the same matrices and reports how far they
    differ, so the manuscript can state the correct one and the reader can see
    that the reported matrix is the ``H_N X`` variant.

2.  Normalisation check.  Block-mean CKA on raw L2-normalised features versus
    the archived z-scored variant, on the same subsample, so the size of the
    difference is on record and the two can never be mixed again.

3.  Cross-dataset CKA.  The claim that cross-dataset CKA indexes dataset
    specificity is withdrawn: for two disjoint samples there is no row
    correspondence, so the HSIC is not a similarity between representations but
    a property of two unrelated Gram matrices.  The script writes the sentence
    that replaces the old claim and stops there; it does not produce a new
    number for a quantity that has no interpretation.

Outputs: R07_cka_definition.csv, R07_cka_definition.md
"""
from __future__ import annotations

import os

import numpy as np

import common as C
import derived as D

N_SUB = 2000
SEED = 20261115


def hsic_from_gram(K, L):
    n = K.shape[0]
    return float(np.trace(K @ L)) / ((n - 1) ** 2)


def cka(K, L):
    return hsic_from_gram(K, L) / np.sqrt(hsic_from_gram(K, K) * hsic_from_gram(K, L * 0 + L))


def cka_sample_centred(X, Y):
    """H_N X, i.e. centre each feature column across samples (Kornblith)."""
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    K, L = Xc @ Xc.T, Yc @ Yc.T
    h = lambda A, B: float(np.trace(A @ B)) / ((A.shape[0] - 1) ** 2)
    return h(K, L) / np.sqrt(h(K, K) * h(L, L))


def cka_row_centred(X, Y):
    """The literal reading of the old sentence: centre each sample vector."""
    Xc = X - X.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    K, L = Xc @ Xc.T, Yc @ Yc.T
    h = lambda A, B: float(np.trace(A @ B)) / ((A.shape[0] - 1) ** 2)
    return h(K, L) / np.sqrt(h(K, K) * h(L, L))


def main():
    C.log("s7 start")
    if not C.CACHE or not os.path.isdir(C.CACHE):
        raise C.SkipStep(
            "the feature cache is not on this machine; this step reads the raw "
            "feature matrices.\n" + C.search_report())

    pairs = [("DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-lvd1689m"),
             ("GFM_SwinB", "MTP_ViT_B_RVSA"),
             ("Sentinel2_SwinB_SI_RGB", "Sentinel2_SwinB_MI_RGB")]
    rows = []
    rng = np.random.default_rng(SEED)
    for ds_ in ["UCMerced_LandUse", "AID"]:
        for a, b in pairs:
            try:
                Xa, sa, _ = C.load(a, ds_)
                Xb, sb, _ = C.load(b, ds_)
            except SystemExit:
                continue
            n = min(Xa.shape[0], Xb.shape[0], N_SUB)
            idx = rng.choice(min(Xa.shape[0], Xb.shape[0]), n, replace=False)
            A = np.asarray(Xa[idx], dtype=np.float64)
            B = np.asarray(Xb[idx], dtype=np.float64)
            raw = cka_sample_centred(A, B)
            roww = cka_row_centred(A, B)
            Az = C.zscore(A)
            Bz = C.zscore(B)
            zs = cka_sample_centred(Az, Bz)
            rows.append({
                "dataset": ds_, "model_a": a, "model_b": b, "n": n,
                "source_a": sa, "source_b": sb,
                "cka_HNX_raw": round(raw, 4),
                "cka_rowcentred_raw": round(roww, 4),
                "abs_diff_centering": round(abs(raw - roww), 4),
                "cka_HNX_zscored": round(zs, 4),
                "abs_diff_zscore": round(abs(raw - zs), 4),
            })
            C.log("  %-20s %-28s x %-28s HNX=%.4f row=%.4f z=%.4f"
                  % (ds_, a, b, raw, roww, zs))

    if not rows:
        C.log("  SKIP: no feature cells available on this machine")
        return
    C.write_csv(os.path.join(C.OUT, "R07_cka_definition.csv"), rows)

    d_center = max(r["abs_diff_centering"] for r in rows)
    d_z = max(r["abs_diff_zscore"] for r in rows)
    lines = ["# CKA definition and normalisation\n"]
    lines.append("| dataset | pair | n | H_N X (raw) | row-centred | |diff| | H_N X (z-scored) | |diff| |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append("| %s | %s x %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f |"
                     % (r["dataset"], r["model_a"], r["model_b"], r["n"],
                        r["cka_HNX_raw"], r["cka_rowcentred_raw"],
                        r["abs_diff_centering"], r["cka_HNX_zscored"],
                        r["abs_diff_zscore"]))
    lines.append("")
    lines.append("Maximum separation between the two centering operators: %.4f. "
                 "Maximum separation between raw and z-scored inputs under the "
                 "same operator: %.4f.\n" % (d_center, d_z))
    lines.append("## Wording adopted in the manuscript\n")
    lines.append("Linear CKA centres across the sample dimension, "
                 "$\\tilde{X} = H_N X$ with $H_N = I_N - \\mathbf{1}_N"
                 "\\mathbf{1}_N^\\top/N$, and the reported matrix is that variant "
                 "computed on the raw L2-normalised feature matrices, on a shared "
                 "subsample of 2,000 images per dataset. The z-scored variant is "
                 "not reported.\n")
    lines.append("## Cross-dataset CKA\n")
    lines.append("The cross-dataset CKA table and its reading are withdrawn. For "
                 "two disjoint samples there is no row correspondence, so the HSIC "
                 "compares two unrelated Gram matrices and its normalised value is "
                 "not a similarity between representations. The quantity is not "
                 "reported in the revised manuscript or in the supplementary "
                 "material, and no claim about dataset-independent geometry is "
                 "made from it.\n")
    C.write_text(os.path.join(C.OUT, "R07_cka_definition.md"), "\n".join(lines) + "\n")
    C.log("s7 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
