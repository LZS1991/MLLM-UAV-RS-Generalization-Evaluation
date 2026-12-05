# -*- coding: utf-8 -*-
"""replace_s18b_shares.py -- put the three-specification Type-II table in place.

Separate from rev21_sm.py because the anchor is a whole table whose row text is
easier to splice by span than to match as one string.

    python replace_s18b_shares.py --dry
    python replace_s18b_shares.py
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

TEX = os.environ.get("R21_SM") or os.path.join(
    "F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析",
    "08_Manuscript_latex_ISPRS", "supporting_materials", "supplementary.tex")

CAPTION = (r"\caption{Type-II partial sums-of-squares shares of the five metrics, in percent, "
           r"under three specifications. Specification A1 omits the family term and is the only one "
           r"in which the paradigm and domain shares are identifiable; A2 adds the paradigm$\times$domain "
           r"interaction, which absorbs both main effects; B replaces paradigm and domain with the family "
           r"term. The shares in a row are portions of the same total, are not additive, and are not "
           r"ranked against one another.}")

TABULAR = r"""\begin{tabular}{llccccc}
\toprule
Metric & Specification & Family & Paradigm & Domain & Dataset & Interaction \\
\midrule
\(R_1\) & A1 & -- & 8.3 & 5.6 & 9.5 & -- \\
 & A2 & -- & 0.0 & 0.0 & 9.5 & 3.8 \\
 & B & 74.2 & -- & -- & 9.5 & -- \\
\(R_3\) & A1 & -- & 7.4 & 9.3 & 7.6 & -- \\
 & A2 & -- & 0.0 & 0.0 & 7.6 & 5.6 \\
 & B & 79.8 & -- & -- & 7.6 & -- \\
\(H_{\mathrm{var}}\) & A1 & -- & 6.6 & 21.4 & 4.8 & -- \\
 & A2 & -- & 0.0 & 0.0 & 4.8 & 6.0 \\
 & B & 80.0 & -- & -- & 4.8 & -- \\
\(R_{\mathrm{mean}}\) & A1 & -- & 7.1 & 3.6 & 0.0 & -- \\
 & A2 & -- & 0.0 & 0.0 & 0.0 & 1.7 \\
 & B & 24.1 & -- & -- & 0.0 & -- \\
\(d^2_{\text{Fr\'echet}}\) & A1 & -- & 1.7 & 9.3 & 0.0 & -- \\
 & A2 & -- & 0.0 & 0.0 & 0.0 & 9.9 \\
 & B & 64.9 & -- & -- & 0.0 & -- \\
\bottomrule
\end{tabular}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if not os.path.isfile(TEX):
        raise SystemExit("not found: %s" % TEX)
    t = open(TEX, "rb").read().decode("utf-8")

    if CAPTION in t and r"\begin{tabular}{llccccc}" in t.split(r"\label{tab:s18b_shares}")[1][:200]:
        print("ALREADY: the three-specification table is in place")
        return 0

    # caption
    k = t.find(r"\caption{Type-II partial sums-of-squares shares")
    if k < 0:
        raise SystemExit("MISS: caption anchor not found")
    end = t.find("}\\label{tab:s18b_shares}", k)
    if end < 0:
        raise SystemExit("MISS: label anchor not found")
    t = t[:k] + CAPTION + t[end + 1:]

    # tabular
    lab = t.find(r"\label{tab:s18b_shares}")
    i = t.find(r"\begin{tabular}", lab)
    j = t.find(r"\end{tabular}", i)
    if i < 0 or j < 0:
        raise SystemExit("MISS: tabular anchor not found")
    t = t[:i] + TABULAR + t[j + len(r"\end{tabular}"):]

    if args.dry:
        print("dry run, no write")
        return 0
    open(TEX, "wb").write(t.encode("utf-8"))
    print("applied S18b shares table; sha1",
          hashlib.sha1(open(TEX, "rb").read()).hexdigest()[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main())
