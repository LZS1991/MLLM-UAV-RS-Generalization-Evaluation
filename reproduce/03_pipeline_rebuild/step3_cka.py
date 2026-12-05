# -*- coding: utf-8 -*-
"""Step 3 -- cross-model linear CKA on the shared image set.

Protocol is the archived 06_Step1 one: per-model z-score (ddof=0), column
centring, linear CKA on the full common sample, i.e.

    CKA = ||X^T Y||_F^2 / ( ||X^T X||_F * ||Y^T Y||_F )

with X and Y already centred. Both models are cut to min(n_A, n_B) rows, which
only matters for the cross-dataset case; on one dataset all models share n.

Outputs
  R10_cka_pairwise_long.csv    one row per (dataset, model a, model b), a<b
  R11_cka_matrix_<dataset>.csv full 32x32 matrix per dataset
  R12_cka_group_block.csv      9x9 group block means (Table 7 of the paper AID)
  R13_cka_summary.csv          per-model mean CKA against the other 31

Cost: 496 pairs x 6 datasets. On the large MLRSNet table (109k x 768) each pair
costs two float64 loads plus two d x d products, so expect several hours for
the full sweep. Use --datasets AID to reproduce the main-text table quickly.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def main():
    ap = C.base_parser("Step 3: cross-model CKA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-cka", type=int, default=2000,
                    help="shared subsample size per dataset; 2000 matches the "
                         "published matrices (0 = use every row)")
    ap.add_argument("--standardize", action="store_true",
                    help="z-score each model before CKA (06_Step1 variant); "
                         "off by default because the published tables use raw "
                         "features")
    ap.add_argument("--datasets-order", default=None,
                    help="comma-separated dataset priority for the long table")
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step3 start (n_cka=%d, standardize=%s)"
          % (args.n_cka, args.standardize))
    feat_dirs, models, datasets = C.resolve_common(args)

    long_rows = []
    block_rows = []
    summary = {m: [] for m in models}

    rng = np.random.default_rng(args.seed)
    for d in datasets:
        C.log("dataset %s" % d)
        mats = [None] * len(models)
        n_common = None
        for i, m in enumerate(models):
            X, p = C.load_features(feat_dirs, m, d)
            if X is None:
                C.log("  missing %s | %s" % (m, d))
                continue
            if m in C.REPAIRED and C._src_of(p, feat_dirs[0]) != "repaired":
                raise SystemExit("[step3] %s | %s resolved to the archived cache" % (m, d))
            n_common = X.shape[0] if n_common is None else min(n_common, X.shape[0])
            mats[i] = X
        n_ok = sum(1 for x in mats if x is not None)
        if n_ok < 2:
            C.log("  fewer than two models, skipped")
            continue

        # one shared index per dataset keeps the whole 32x32 matrix coherent
        n_use = n_common if args.n_cka <= 0 else min(n_common, args.n_cka)
        if n_use < n_common:
            idx = np.sort(rng.choice(n_common, n_use, replace=False))
        else:
            idx = np.arange(n_common)
        M = np.full((len(models), len(models)), np.nan)
        for i in range(len(models)):
            if mats[i] is None:
                continue
            A = mats[i][idx]
            if args.standardize:
                A = C.zscore(A)
            M[i, i] = 1.0
            for j in range(i + 1, len(models)):
                if mats[j] is None:
                    continue
                B = mats[j][idx]
                if args.standardize:
                    B = C.zscore(B)
                v = C.cka_hsic(A, B, n=0)
                M[i, j] = M[j, i] = round(v, 4)
                long_rows.append({"dataset": d, "model_a": models[i],
                                  "model_b": models[j], "cka": "%.4f" % v,
                                  "n": int(n_use)})
                summary[models[i]].append(v)
                summary[models[j]].append(v)
            del A
            C.log("  %-26s done (%d pairs)" % (models[i], len(models) - i - 1))

        mat_rows = []
        for i, m in enumerate(models):
            row = {"model": m}
            for j, m2 in enumerate(models):
                row[m2] = "" if np.isnan(M[i, j]) else "%.4f" % M[i, j]
            mat_rows.append(row)
        C.write_csv(os.path.join(args.out, "R11_cka_matrix_%s.csv" % d), mat_rows)

        # 9x9 group block means
        groups = C.GROUP_ORDER
        gidx = {g: [i for i, m in enumerate(models) if C.model_group(m) == g] for g in groups}
        for ga in groups:
            if not gidx[ga]:
                continue
            row = {"group": ga}
            for gb in groups:
                if not gidx[gb]:
                    continue
                vals = [M[i, j] for i in gidx[ga] for j in gidx[gb]
                        if i != j and not np.isnan(M[i, j])]
                row[gb] = "%.3f" % float(np.mean(vals)) if vals else ""
            block_rows.append({"dataset": d, **row})
        del mats, M

    C.write_csv(os.path.join(args.out, "R10_cka_pairwise_long.csv"), long_rows)
    C.write_csv(os.path.join(args.out, "R12_cka_group_block.csv"), block_rows)
    srows = []
    for m in models:
        if summary[m]:
            v = np.array(summary[m])
            srows.append({"model": m, "group": C.model_group(m),
                          "cka_mean": "%.4f" % v.mean(), "n_pairs": int(v.size)})
    C.write_csv(os.path.join(args.out, "R13_cka_summary.csv"), srows)

    C.log("step3 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
