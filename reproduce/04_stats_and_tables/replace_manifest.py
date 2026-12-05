# -*- coding: utf-8 -*-
"""replace_manifest.py -- three groups of rows in the SM data manifest.

Adds the S18b, S20.3b/S20.5 and S13.5 rows.  Idempotent.

    python replace_manifest.py --dry
    python replace_manifest.py
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

TEX = os.environ.get("R21_SM") or os.path.join(
    "F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析",
    "08_Manuscript_latex_ISPRS", "supporting_materials", "supplementary.tex")

PAIRS = [
    (r"S18b & \path{supplement/S18b_Mixed_Effects/mixed_effects_summary.csv} + \path{supplement/S18b_Mixed_Effects/all_models_results.json} & CSV+JSON & Mixed-effects ICC and conditional variance partition \\",
     r"S18b & \path{tables/S18b_nested_variance_components.csv} & CSV (5 rows) & Nested family $>$ checkpoint $>$ backbone$\times$benchmark variance components and ICCs with leave-one-family-out ranges \\"
     "\n"
     r"S18b & \path{tables/S18b_typeii_shares.csv} & CSV (15 rows) & Type-II partial sums-of-squares shares under three specifications \\"),
    (r"S20 & \path{tables/S20.4_wilcoxon.csv} & CSV (32 rows) & Per-pair Wilcoxon signed-rank tests, P1-D5 contrasts (S20.4) \\",
     r"S20 & \path{tables/S20.4_wilcoxon.csv} & CSV (32 rows) & Per-pair Wilcoxon signed-rank tests, P1-D5 contrasts (S20.4) \\"
     "\n"
     r"S20 & \path{tables/S20.3b_spearman_familyblock.csv} & CSV (6 rows) & Family-block intervals, permutation $p$ and BH $q$ for the six off-diagonal pairs of the four-metric set \\"
     "\n"
     r"S20 & \path{tables/S20.5_model_level_association.csv} + \path{tables/S20.5_model_level_table.csv} & CSV (24 + 32 rows) & Model-level association between the four geometric descriptors and five task scores (S20.5) \\"),
]

ANCHOR = r"S13 & \path{tables/S13_detector_preliminary_trials.csv}"
ROW = (r"S13 & \path{tables/S13.5_retrieval_random_baseline.csv} + \path{tables/S13.5b_retrieval_excess_by_group.csv} + "
       r"\path{tables/S13.5c_source_overlap_audit.csv} & CSV & Class-frequency retrieval baseline, same-source overlap audit "
       r"and group-level excess over chance (S13.6) \\")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(TEX):
        raise SystemExit("not found: %s" % TEX)
    t = open(TEX, "rb").read().decode("utf-8")
    changed = 0

    for a, b in PAIRS:
        if b in t:                    # the new rows contain the old one
            print("ALREADY:", a[:40])
        elif a in t:
            t = t.replace(a, b, 1)
            changed += 1
        else:
            print("MISS   :", a[:60])

    lines = t.split("\n")
    have = any(l.startswith(r"S13 & \path{tables/S13.5_retrieval_random_baseline.csv}")
               for l in lines)
    if not have:
        idx = next((i for i, l in enumerate(lines) if l.startswith(ANCHOR)), None)
        if idx is None:
            print("MISS   : S13 detector row")
        else:
            lines.insert(idx + 1, ROW)
            changed += 1
    else:
        print("ALREADY: S13.5 manifest row")
    t = "\n".join(lines)

    if args.dry:
        print("dry run, %d change(s) pending, no write" % changed)
        return 0
    open(TEX, "wb").write(t.encode("utf-8"))
    print("applied %d change(s); sha1 %s"
          % (changed, hashlib.sha1(open(TEX, "rb").read()).hexdigest()[:12]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
