# -*- coding: utf-8 -*-
"""check_paths.py -- say what this machine has and where it looked.

Run this first on a new machine.  It prints the resolved data root, the
feature cache, the output folder, every directory searched for the derived
products and for the manuscript tables, and one line per input that a step
needs.

    python check_paths.py

If something is missing, set one of the environment variables below to the
right folder and run again.

    R15_DATA_ROOT   root that contains 00_Result/cache (and usually tables/)
    R15_PREV        folder holding R01_..R32_ derived products
    R15_TABLES      folder holding S13.1_clustering_metrics.csv etc.
    R15_OUT         output folder
"""
from __future__ import annotations

import os

import common as C
import derived as D

NEEDED = [
    ("derived", "R01_pca_per_model_dataset.csv", "s2 s3 s4 s8 s9"),
    ("derived", "R02_frechet_per_pair.csv", "s1 helper"),
    ("derived", "R03_frechet_summary.csv", "s2 s3 s4 s8"),
    ("derived", "R14_clustering.csv", "s8 s9"),
    ("derived", "R15_knn.csv", "s8 s9"),
    ("table", "S13.1_clustering_metrics.csv", "s3 s4 s8"),
    ("table", "S13.2_kNN_metrics_summary.csv", "s3 s4 s8"),
    ("table", "S13.3_fisher_metrics.csv", "s4 s8"),
    ("table", "S13.4_retrieval_evaluation.csv", "s4 s5 s8"),
    ("table", "feature_space_metrics_summary_per_model.csv", "s2 s3"),
    ("table", "S12_CKA_group_block_all_datasets.csv", "s8"),
    ("table", "S12_CKA_Matrix_AID.csv", "s8"),
]


def main():
    print("=" * 74)
    print("04_stats_and_tables path check")
    print("=" * 74)
    print(C.search_report())
    print("-" * 74)

    raw_ok = bool(C.CACHE) and os.path.isdir(C.CACHE)
    print("raw feature cache needed by  s0 s1 s7 : %s"
          % ("OK" if raw_ok else "MISS (those steps will be skipped)"))

    det_ok = bool(C.FEAT_DET) and os.path.isdir(C.FEAT_DET)
    print("object-crop features needed by s5 s6  : %s"
          % ("OK" if det_ok else "MISS (s5/s6 will be skipped)"))

    print("-" * 74)
    missing = 0
    for kind, name, who in NEEDED:
        p = C.prev_path(name) if kind == "derived" else C.table_path(name)
        ok = os.path.isfile(p)
        if not ok:
            missing += 1
        print("  %-6s %-46s %-12s %s"
              % ("OK" if ok else "MISS", name, who, "" if ok else p))
    print("-" * 74)

    if missing == 0:
        print("all derived inputs found: s2 s3 s4 s8 s9 can run here")
    else:
        print("%d inputs missing. Put them in one folder and set" % missing)
        print("  R15_PREV / R15_TABLES   (Windows: set R15_TABLES=E:\\path\\tables)")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
