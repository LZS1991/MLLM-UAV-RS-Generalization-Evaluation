# -*- coding: utf-8 -*-
"""add_s10b.py -- main-text Sec. 3.2 robustness paragraph + SM S10b subsection.

Numbers come from R01_frechet_model_summary.csv / R01_frechet_robustness.json,
which s1 writes.  Idempotent: run again and it reports ALREADY.

    python add_s10b.py --dry
    python add_s10b.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys

import common as C

MAIN = os.environ.get("R21_TEX") or os.path.join(C.PAPER, "manuscript_ISPRS.tex")
SM = os.environ.get("R21_SM") or os.path.join(
    C.PAPER, "supporting_materials", "supplementary.tex")

ANCHOR_MAIN = ("Each per-model value is the unweighted mean over the 15 dataset pairs, "
               "and the spread across pairs is reported in SM~\\suppref{10}.")

PARA = ANCHOR_MAIN + (
    " Three standardisation protocols were compared on the same pairs "
    "(SM~\\suppref{10}). Keeping the per-pair standardisation but reducing every "
    "dataset to an equal sample size of 2{,}000 images with five draws preserves "
    "the model ordering (Spearman $\\rho=0.988$, Kendall $\\tau=0.94$, at most "
    "three positions of change), and a single standardisation shared by all six "
    "datasets of a backbone leaves it equally intact ($\\rho=0.988$, $\\tau=0.93$, "
    "at most four positions). The per-pair scheme reproduces the archived pair "
    "distances to $1\\times10^{-4}$, so the three differ only in the transform and "
    "not in the covariance estimator. The checkpoints whose diagnostic cell "
    "depends on the cut-point of 670 keep their side under all three protocols, "
    "with GFM-SwinB at 278.0, 277.5 and 267.5 and MTP-ViT-B at 572.2, 598.3 and "
    "547.1 below it and MTP-ViT-L at 683.5, 724.9 and 672.7 above it. Thirty-one "
    "of the 32 backbones keep their side in every scheme; DeiT3-L, at 655.3, "
    "677.7 and 665.6, straddles the cut-point and is reported as cut-point "
    "sensitive rather than assigned to a cell. The measured distance is therefore "
    "robust to the standardisation choice within this collection, while remaining "
    "a property of the stated protocol rather than a distance between "
    "remote-sensing and natural-scene domains.")

ANCHOR_SM = "\\subsection{S11: SEP Domain Decoupling Pairs, Per-Model SEP Metrics on 6 Datasets (Sec. V-A)}"

HEAD = r"""\subsubsection{S10b: Sensitivity of the Cross-Dataset Distance to the Standardisation Protocol}

\begin{quote}
\textbf{Note}. The published distance standardises each dataset pair on its own pooled matrix (scheme A). Two alternatives are evaluated here on the same 32 backbones and the same 15 dataset pairs. Scheme B estimates one mean and one standard deviation per backbone on the pooled six-dataset matrix, so all fifteen pair distances of that backbone live in a single common transform. Scheme C keeps the per-pair standardisation of scheme A but reduces every dataset to 2{,}000 images with five independent draws, so the only difference from A is that both members of a pair have equal sample size.

Scheme A returns the published values to within $1\times10^{-4}$ over all 32 backbones, which is the implementation check: the three schemes differ only in the transform, not in the covariance estimator. The comparison is therefore a test of the protocol rather than of the code.
\end{quote}

\begin{table}[!ht]
\centering\footnotesize
\caption{Cross-dataset distance under the three standardisation protocols, sorted by scheme A. Ranks are over the 32 backbones and count from the shortest distance.}\label{tab:s10b}
\begin{tabular}{lcccccc}
\toprule
Model & $d^2_A$ & $d^2_B$ & $d^2_C$ & rank A & rank B & rank C \\
\midrule
"""

TAIL = r"""
\bottomrule
\end{tabular}
\end{table}

\textbf{Reading}. The model ordering is not an artefact of the per-pair standardisation. Spearman rank correlation between A and B is 0.988 and between A and C 0.988, Kendall's $\tau$ is 0.927 and 0.935, and no backbone moves by more than four positions under B or by more than three under C. The two checkpoints whose cell assignment depends on the distance cut-point keep their side in all three schemes: GFM-SwinB gives 278.0, 277.5 and 267.5, and MTP-ViT-B 572.2, 598.3 and 547.1, all below the cut-point of 670, whereas MTP-ViT-L gives 683.5, 724.9 and 672.7, all above it. Of the 32 backbones, 31 keep their side of 670 in every scheme; the exception is DeiT3-L, at 655.3 under A, 677.7 under B and 665.6 under C, which straddles the cut-point and is therefore reported as cut-point sensitive rather than as a member of either cell.

The magnitude shifts are small where the sample-to-dimension ratio is comfortable and grow where it is not. Mean $|A-B|$ is 19.8 and mean $|A-C|$ is 28.5; the largest shift under C is RSP-ResNet-50, from 213.0 to 325.7, and the three backbones of dimension 1{,}536 or 2{,}048 shift by 87.8 on average against 22.4 for the remaining 29. An equal-size subsample of 2{,}000 in more than 1{,}500 dimensions leaves the covariance estimate close to singular, so scheme C is read as a sensitivity check for the narrow backbones and as indicative only for the three widest ones. Scheme B, which keeps the full sample, shows no such dependence on width (Spearman of $|A-B|$ against $d_{\mathrm{feat}}$ is $-0.04$).

\begin{quote}
\textbf{Data source}. \path{tables/S10b_frechet_standardisation_robustness.csv} (per-model values and ranks under all three schemes), \path{tables/S10b_frechet_robustness.json} (rank statistics), and the three per-pair tables \path{tables/S10b_frechet_pairs_schemeA.csv}, \path{tables/S10b_frechet_pairs_schemeB.csv}, \path{tables/S10b_frechet_pairs_schemeC.csv} (480 rows each). Produced by \path{04_stats_and_tables/s1_frechet_robust.py}.
\end{quote}"""

FILES = [("R01_frechet_model_summary.csv", "S10b_frechet_standardisation_robustness.csv"),
         ("R01_frechet_robustness.json", "S10b_frechet_robustness.json"),
         ("R01_frechet_pairs_schemeA.csv", "S10b_frechet_pairs_schemeA.csv"),
         ("R01_frechet_pairs_schemeB.csv", "S10b_frechet_pairs_schemeB.csv"),
         ("R01_frechet_pairs_schemeC.csv", "S10b_frechet_pairs_schemeC.csv")]


def table_body():
    src = os.path.join(C.OUT, "R01_frechet_model_summary.csv")
    if not os.path.isfile(src):
        raise C.SkipStep("run s1 first: %s is absent" % src)
    rows = list(csv.DictReader(open(src, encoding="utf-8-sig")))
    rows.sort(key=lambda r: float(r["d2_A"]))
    return "\n".join(
        "%s & %s & %s & %s & %d & %d & %d \\\\" % (
            r["model"].replace("_", "-"), r["d2_A"], r["d2_B"], r["d2_C"],
            int(r["rank_A"]), int(r["rank_B"]), int(r["rank_C"])) for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    changed = []

    for path, anchor, new in ((MAIN, ANCHOR_MAIN, PARA),
                              (SM, ANCHOR_SM, HEAD + table_body() + TAIL + "\n\n" + ANCHOR_SM)):
        if not os.path.isfile(path):
            raise C.SkipStep("not found: %s" % path)
        t = open(path, "rb").read().decode("utf-8")
        if new in t:
            print("ALREADY:", os.path.basename(path))
            continue
        if anchor not in t:
            raise C.SkipStep("MISS anchor in %s: %s" % (path, anchor[:60]))
        t = t.replace(anchor, new, 1)
        if not args.dry:
            open(path, "wb").write(t.encode("utf-8"))
        changed.append(path)

    for a, b in FILES:
        s = os.path.join(C.OUT, a)
        if os.path.isfile(s) and not args.dry:
            shutil.copy2(s, os.path.join(C.PAPER_TABLES, b))

    if args.dry:
        print("dry run: %d file(s) would change" % len(changed))
        return 0
    for path in changed:
        print("updated", os.path.basename(path),
              hashlib.sha1(open(path, "rb").read()).hexdigest()[:12])
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
