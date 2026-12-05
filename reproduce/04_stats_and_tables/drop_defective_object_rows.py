# -*- coding: utf-8 -*-
"""drop_defective_object_rows.py -- remove GFM and the MTP pair from Table 9.

The object-crop features of those three checkpoints were produced by a broken
loader (GFM: Swin-T built, Swin-B checkpoint, 0/190 tensors matching; MTP:
init_weights never called, 8/245 and 20/509 matching).  Their numbers are
therefore computed from near-random weights and are withdrawn rather than
footnoted.

Consequences handled here:
  * Table 9 drops from nine rows to seven
  * main text "nine groups" -> "seven groups" where it counts groups
  * the two sentences that quote 0.056 / 0.077 are deleted
  * S13.6 excess table drops the two rows
  * S13.3 no longer quotes the three distance ratios
  * s8 audit expectations are updated separately

    python drop_defective_object_rows.py --dry
    python drop_defective_object_rows.py
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

import common as C

MAIN = os.environ.get("R21_TEX") or os.path.join(C.PAPER, "manuscript_ISPRS.tex")
SM = os.environ.get("R21_SM") or os.path.join(
    C.PAPER, "supporting_materials", "supplementary.tex")

ITEMS = []


def add(label, old, new, target="main"):
    ITEMS.append((label, old, new, target))


# ---------------------------------------------------------------- Table 9
add("tab9/rows",
    "\t\tSS-Disc(N) & 0.748 & 0.911 & 0.748 & $+$0.357 \\\\\n"
    "\t\tSup(RS-MTP)$^{\\dagger}$ & 0.651 & 0.614 & 0.468 & $+$0.077 \\\\\n"
    "\t\tMIM(RS) & 0.625 & 0.867 & 0.591 & $+$0.201 \\\\\n"
    "\t\tMIM(N) & 0.619 & 0.878 & 0.643 & $+$0.252 \\\\\n"
    "\t\tMIM(RS-GFM)$^{\\dagger}$ & 0.578 & 0.546 & 0.446 & $+$0.056 \\\\\n"
    "\t\tSS-Disc(RS) & 0.547 & 0.785 & 0.591 & $+$0.201 \\\\\n",
    "\t\tSS-Disc(N) & 0.748 & 0.911 & 0.748 & $+$0.357 \\\\\n"
    "\t\tMIM(RS) & 0.625 & 0.867 & 0.591 & $+$0.201 \\\\\n"
    "\t\tMIM(N) & 0.619 & 0.878 & 0.643 & $+$0.252 \\\\\n"
    "\t\tSS-Disc(RS) & 0.547 & 0.785 & 0.591 & $+$0.201 \\\\\n")

add("tab9/caption",
    "$^{\\dagger}$The object-crop features of GFM-SwinB and of the two MTP checkpoints were extracted before the weight-loading correction; their three entries are reproduced for completeness, are not certified against the corrected release, and support no statement in the text (SM~\\suppref{13}).}",
    "The two groups whose object-crop features were extracted with a defective loader, MIM(RS-GFM) and Sup(RS-MTP), are omitted: their weight loading is documented as broken in SM~\\suppref{13}, so no object-level value is reported for them in either direction.}")

# ---------------------------------------------------------------- Sec. 5.3
add("S5.3/chance-reading",
    "Measured against that reference the ordering of the groups changes: SS-Disc(N) exceeds chance by 0.357 in mAP, the four mainstream RS and aerial groups by 0.090 to 0.279, and the two RS-specialized groups by 0.056 (GFM) and 0.077 (the MTP pair), so the separation that looks wide in the raw column is mostly a difference in how far each group rises above an identical chance floor.",
    "Measured against that reference the ordering of the seven groups with valid object-crop features changes: SS-Disc(N) exceeds chance by 0.357 in mAP and the remaining six by 0.030 to 0.279, so the separation that looks wide in the raw column is mostly a difference in how far each group rises above an identical chance floor.")

# ---------------------------------------------------------------- Sec. 7.1
add("S7.1/object-scores",
    " Their object-level scores are the two weakest in the collection once the class-frequency baseline is removed (0.056 and 0.077 above chance in mAP, against 0.357 for the strongest group and 0.030 for the two Sentinel2 checkpoints), but the object-crop features of these three checkpoints were extracted before the weight-loading correction, so the entries are printed for completeness and no claim about object-level separability is made for them here.",
    " Their object-crop features are not usable: the three checkpoints were extracted with a defective loader, so no object-level value is reported for them, and the object-level comparison of Table~\\ref{tab:fisher} covers the seven groups whose extraction is sound.")

# ---------------------------------------------------------------- counts
add("abstract/seven",
    "by 0.03 to 0.36 in mean average precision across the nine groups",
    "by 0.03 to 0.36 in mean average precision across the seven groups")

add("highlights/seven",
    "by 0.03-0.36 mAP across the nine groups",
    "by 0.03-0.36 mAP across the seven groups")

add("intro/seven",
    "by 0.03 to 0.36 in mAP across the nine groups",
    "by 0.03 to 0.36 in mAP across the seven groups")

# ---------------------------------------------------------------- SM S13.6
add("S13.6/rows",
    "SS-Disc(N) & 12 & 0.748 & 0.390 & $+$0.357 \\\\\n"
    "Sup(RS-MTP) & 12 & 0.468 & 0.390 & $+$0.077 \\\\\n"
    "MIM(RS) & 30 & 0.591 & 0.390 & $+$0.201 \\\\\n"
    "MIM(N) & 36 & 0.643 & 0.390 & $+$0.252 \\\\\n"
    "MIM(RS-GFM) & 6 & 0.446 & 0.390 & $+$0.056 \\\\\n"
    "SS-Disc(RS) & 24 & 0.591 & 0.390 & $+$0.201 \\\\",
    "SS-Disc(N) & 12 & 0.748 & 0.390 & $+$0.357 \\\\\n"
    "MIM(RS) & 30 & 0.591 & 0.390 & $+$0.201 \\\\\n"
    "MIM(N) & 36 & 0.643 & 0.390 & $+$0.252 \\\\\n"
    "SS-Disc(RS) & 24 & 0.591 & 0.390 & $+$0.201 \\\\",
    target="sm")

add("S13.6/caption",
    "\\caption{Retrieval Excess Over the Class-Frequency Baseline by Paradigm$\\times$Domain Group}",
    "\\caption{Retrieval Excess Over the Class-Frequency Baseline by Paradigm$\\times$Domain Group (seven groups with valid object-crop features)}",
    target="sm")

# ---------------------------------------------------------------- SM S13.3
add("S13.3/quote",
    " GFM and MTP show distance-ratio means of 0.58-0.67 (computed from \\path{tables/S13.3_fisher_metrics.csv}, validation split, with GFM 0.578, MTP-ViT-B 0.673, and MTP-ViT-L 0.630).",
    "",
    target="sm")

add("S13.3/caveat",
    "\\textbf{Feature-version caveat}. The object-crop features of GFM-SwinB, MTP-ViT-B-RVSA and MTP-ViT-L-RVSA were extracted before the weight-loading correction described in S7. Their entries in this subsection and in S13.4 are therefore reproduced from the archived extraction and are \\emph{not} certified against the corrected release; the main text prints them with a dagger and draws no conclusion from them.",
    "\\textbf{Feature-version caveat}. The object-crop features of GFM-SwinB, MTP-ViT-B-RVSA and MTP-ViT-L-RVSA were extracted with a defective loader: GFM was built as Swin-Tiny and its Swin-Base checkpoint loaded with \\texttt{strict=False}, which matches 0 of 190 tensors, and the two MTP checkpoints were constructed without their \\texttt{init\\_weights()} call, which matches 8 of 245 and 20 of 509. Their rows in this subsection and in S13.4 are therefore computed from near-random weights, are \\emph{withdrawn}, and are excluded from the main-text table and from every ranking statement. The remaining 29 checkpoints use the same loader as the published image-level results and are unaffected.",
    target="sm")


def sha1_12(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    texts = {}
    for path in (MAIN, SM):
        if not os.path.isfile(path):
            raise C.SkipStep("not found: %s" % path)
        texts[path] = open(path, "rb").read().decode("utf-8")
    before = {p: sha1_12(p) for p in texts}

    todo, already, miss = [], [], []
    for label, old, new, target in ITEMS:
        path = MAIN if target == "main" else SM
        t = texts[path]
        if new and new != old and new in t:
            already.append(label)
        elif old in t:
            todo.append((label, old, new, path))
        else:
            miss.append(label)

    print("items     : %d total, %d to apply, %d already, %d missed"
          % (len(ITEMS), len(todo), len(already), len(miss)))
    for m in miss:
        print("  MISS", m)
    if miss:
        return 2
    for a in already:
        print("  ALREADY", a)
    if args.dry:
        print("dry run, no write")
        return 0

    for label, old, new, path in todo:
        texts[path] = texts[path].replace(old, new, 1)
        print("  applied", label)
    for path, t in texts.items():
        if sha1_12(path) != hashlib.sha1(t.encode("utf-8")).hexdigest()[:12]:
            open(path, "wb").write(t.encode("utf-8"))
            print("wrote", os.path.basename(path), sha1_12(path),
                  "(was %s)" % before[path])
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
