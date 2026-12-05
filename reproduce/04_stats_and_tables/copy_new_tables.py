# -*- coding: utf-8 -*-
"""copy_new_tables.py -- put the ten new CSV tables into the manuscript folder.

The source of truth is the run output directory, so this works after a rollback
of the manuscript directory.  Idempotent; verifies size after copying.

    python copy_new_tables.py
"""
from __future__ import annotations

import os
import shutil
import sys

import common as C

PAIRS = [
    ("R03_variance_components.csv", "S18b_nested_variance_components.csv"),
    ("R03_typeii_shares.csv", "S18b_typeii_shares.csv"),
    ("R03_spearman_familyblock.csv", "S20.3b_spearman_familyblock.csv"),
    ("R04_association.csv", "S20.5_model_level_association.csv"),
    ("R04_model_level_table.csv", "S20.5_model_level_table.csv"),
    ("R05_class_frequency_baseline.csv", "S13.5_retrieval_random_baseline.csv"),
    ("R05_retrieval_excess_by_group.csv", "S13.5b_retrieval_excess_by_group.csv"),
    ("R05_source_overlap_audit.csv", "S13.5c_source_overlap_audit.csv"),
    ("R02_normalised_frechet.json", "S10_normalised_frechet.json"),
    ("R06_grouping_metadata_audit.csv", "S23b_grouping_metadata_audit.csv"),
]


def main():
    dst = C.PAPER_TABLES
    if not os.path.isdir(dst):
        print("MISS target folder:", dst)
        return 2
    ok = 0
    for a, b in PAIRS:
        s = os.path.join(C.OUT, a)
        d = os.path.join(dst, b)
        if not os.path.isfile(s):
            print("MISS source:", s)
            continue
        shutil.copy2(s, d)
        same = os.path.getsize(d) == os.path.getsize(s)
        print(("OK  " if same else "BAD "), b, os.path.getsize(d), "bytes")
        ok += same
    print("%d of %d copied into %s" % (ok, len(PAIRS), dst))
    return 0 if ok == len(PAIRS) else 1


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
