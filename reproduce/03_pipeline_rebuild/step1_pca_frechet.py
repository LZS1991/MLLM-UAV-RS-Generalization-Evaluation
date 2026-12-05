# -*- coding: utf-8 -*-
"""Step 1 -- PCA geometry and cross-dataset Frechet distance.

Outputs
  R01_pca_per_model_dataset.csv   r1 / R3 / H_var / R_mean for all cells
  R02_frechet_per_pair.csv        all 15 unordered pairs per model, with the
                                  mean term and the covariance term separated
  R03_frechet_summary.csv         per-model mean over the 15 pairs
  R04_group_pca.csv               nine-group aggregates (Table 5 in the paper)
  R05_group_frechet.csv           nine-group distance aggregates

The Frechet implementation is the one validated against the archived value
2087.1613 for GFM_SwinB on the archived features and 278.0177 on the repaired
features, see 01_extraction_audit/F_frechet_recheck.py.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    ap = C.base_parser("Step 1: PCA geometry + Frechet distance")
    ap.add_argument("--skip-frechet", action="store_true",
                    help="only recompute the PCA block (much faster)")
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step1 start")
    feat_dirs, models, datasets = C.resolve_common(args)

    pca_rows = []
    fre_rows = []
    fre_sum = []

    for m in models:
        feats = {}
        for d in datasets:
            X, p = C.load_features(feat_dirs, m, d)
            if X is None:
                C.log("  skip %s | %s (missing)" % (m, d))
                continue
            feats[d] = X
            met = C.pca_metrics(X)
            pca_rows.append({"model": m, "dataset": d, "group": C.model_group(m),
                             "r1": "%.6f" % met["r1"], "R3": "%.6f" % met["R3"],
                             "H_var": "%.6f" % met["H_var"],
                             "R_mean": "%.6f" % met["R_mean"], "d_feat": met["d_feat"],
                             "n": int(X.shape[0])})
            if not args.skip_frechet:
                del X
        C.log("  PCA done: %s (%d datasets)" % (m, len(feats)))

        if args.skip_frechet or len(feats) < 2:
            continue

        d2s = []
        for a, b in itertools.combinations(sorted(feats), 2):
            XA, XB = feats[a], feats[b]
            ZA, ZB = C.standardise_pair(XA, XB)
            mt, ct = C.frechet_pair(ZA, ZB)
            del ZA, ZB
            d2 = mt + ct
            d2s.append(d2)
            fre_rows.append({"model": m, "pair": "%s_vs_%s" % (a, b),
                             "nA": int(XA.shape[0]), "nB": int(XB.shape[0]),
                             "mean_term": "%.4f" % mt, "cov_term": "%.4f" % ct,
                             "d2_frechet": "%.4f" % d2,
                             "mean_share": "%.4f" % (mt / d2 if d2 > 0 else 0.0)})
            C.log("    %s %s vs %s  d2=%.2f" % (m, a, b, d2))

        fre_sum.append({"model": m, "group": C.model_group(m),
                        "n_pairs": len(d2s),
                        "d2_frechet_mean": "%.4f" % float(np.mean(d2s)),
                        "d2_frechet_sd": "%.4f" % float(np.std(d2s, ddof=1))})
        del feats

    C.write_csv(os.path.join(args.out, "R01_pca_per_model_dataset.csv"), pca_rows)
    if fre_rows:
        C.write_csv(os.path.join(args.out, "R02_frechet_per_pair.csv"), fre_rows)
        C.write_csv(os.path.join(args.out, "R03_frechet_summary.csv"), fre_sum)

    # ---- nine-group aggregates (Table 5 of the paper)
    per_model = {}
    for r in pca_rows:
        per_model.setdefault(r["model"], []).append(r)
    agg_rows = []
    for m, rs in per_model.items():
        g = C.model_group(m)
        row = {"model": m, "group": g, "n_datasets": len(rs)}
        for k in ("r1", "R3", "H_var"):
            v = np.array([float(x[k]) for x in rs])
            row[k + "_mean"] = "%.4f" % v.mean()
            row[k + "_sd"] = "%.4f" % (v.std(ddof=1) if v.size > 1 else 0.0)
        if fre_sum:
            hit = [x for x in fre_sum if x["model"] == m]
            row["d2_frechet_mean"] = hit[0]["d2_frechet_mean"] if hit else ""
        agg_rows.append(row)
    C.write_csv(os.path.join(args.out, "R06_per_model_means.csv"), agg_rows)

    group_rows = []
    for g in C.GROUP_ORDER:
        sel = [r for r in agg_rows if r["group"] == g]
        if not sel:
            continue
        out = {"group": g, "N": len(sel)}
        for k in ("r1", "R3", "H_var"):
            v = np.array([float(x[k + "_mean"]) for x in sel])
            out[k] = "%.3f" % v.mean()
            out[k + "_sd"] = "%.3f" % (v.std(ddof=1) if v.size > 1 else 0.0)
        if fre_sum:
            v = np.array([float(x["d2_frechet_mean"]) for x in sel])
            out["d2_frechet"] = "%.1f" % v.mean()
        group_rows.append(out)
    C.write_csv(os.path.join(args.out, "R04_group_pca.csv"), group_rows)

    C.log("step1 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
