# -*- coding: utf-8 -*-
"""rev21_main.py -- re-apply the 2026-11-15 revision to manuscript_ISPRS.tex.

Written because the manuscript folder was rolled back to its R20 state overnight
(sha1 08e6794aa32b), which discarded the direct edits.  Every item is an exact
string replacement with an idempotence check, so the script can be run again at
any time: items already applied print ALREADY, items whose anchor is absent
print MISS and the script refuses to write anything.

    python rev21_main.py --dry     # report only
    python rev21_main.py           # apply, then verify
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys

TEX = os.environ.get("R21_TEX") or os.path.join(
    "F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析",
    "08_Manuscript_latex_ISPRS", "manuscript_ISPRS.tex")

# (label, old, new)
ITEMS = []


def add(label, old, new):
    ITEMS.append((label, old, new))


# ---------------------------------------------------------------- abstract
add("abstract/family-decomposition",
    "After accounting for model-family clustering, no paradigm-level difference in variance concentration is detected in this collection; because paradigm labels are partly nested within families, this absence of detection is not evidence that the paradigms are equivalent, and the apparent ranking is reported as conditional on the evaluated recipes. Two RS-specialized encoders illustrate how far geometry can diverge from downstream behaviour: GFM concentrates variance in a few directions while its measured cross-dataset distance stays short, whereas the MTP pair shows only ordinary concentration yet ranks second among the nine groups on both scene-level clustering and $k$-NN. No single geometric descriptor reproduces the ordering of the downstream scores across the 32 checkpoints, and object-level separability on separate object-crop benchmarks does not follow the same ordering as the scene-level metrics.",
    "Under exploratory family-block analyses, no paradigm-level difference in variance concentration is detected in this collection; because paradigm labels are partly nested within families, this absence of detection is not evidence that the paradigms are equivalent, and the apparent ranking is reported as conditional on the evaluated recipes. A nested decomposition of the 30 backbones that belong to multi-member families shows that the checkpoint-within-family component is negligible once the family is known, so the between-backbone structure is family-level rather than paradigm-level, whereas the backbone-by-benchmark component is the largest single term and carries 0.73 to 0.94 of the variance of the three geometric metrics; the choice of evaluation benchmark therefore contributes at least as much as the choice of backbone. Two RS-specialized encoders illustrate how far geometry can diverge from downstream behaviour: GFM concentrates variance in a few directions while its measured cross-dataset distance stays short, whereas the MTP pair shows only ordinary concentration yet ranks second among the nine groups on both scene-level clustering and $k$-NN. At the model level no geometric descriptor accounts for more than about one third of the rank variance of the downstream scores ($|\\rho|\\le 0.59$), and the concentration and cross-dataset-distance axes are close to uncorrelated, so the two have to be read jointly rather than collapsed into one quality score. Object-level retrieval exceeds a class-frequency-matched random ranking by 0.03 to 0.36 in mean average precision across the nine groups, because that random baseline itself ranges from 0.08 to 0.90 across the six detection datasets, so a non-zero retrieval score is not by itself evidence of object-level separability.")

add("abstract/split-caveat",
    "The analysis is descriptive and does not estimate causal effects of paradigm or data source.",
    "The analysis is descriptive and does not estimate causal effects of paradigm or data source, and the scene-level accuracies are estimated under a random image-level split rather than under a source- or region-disjoint split.")

# ---------------------------------------------------------------- highlights
add("highlights",
    "\\item GFM and MTP depart from the base paradigms in opposite geometric directions, and neither the distance axis nor the concentration axis alone reproduces the ranking of downstream scores in this collection.\n\\item Low scene-classification scores coexist with non-zero object-crop separability in the most concentrated checkpoint.",
    "\\item Checkpoint identity adds almost nothing within a family; benchmark identity carries 0.73-0.94 of the geometric variation.\n\\item GFM and MTP depart from the base paradigms in opposite geometric directions, and neither the distance axis nor the concentration axis alone reproduces the ranking of downstream scores in this collection.\n\\item Object-level retrieval exceeds a class-frequency-matched chance level by 0.03-0.36 mAP across the nine groups, not by the raw magnitudes the protocol reports.")

# ---------------------------------------------------------------- introduction
add("intro/family-claim",
    "Across 32 backbones and 12 RS datasets, model-family identity accounts for the largest conditional share of the variation in the current collection. After family-aware inference, no paradigm-level difference in PCA variance concentration is detected. Two RS-specialized encoders illustrate how far geometry can diverge from downstream behaviour: GFM concentrates variance in a few directions while its measured cross-dataset distance stays short, whereas the MTP pair shows only ordinary concentration yet ranks second among the nine groups on both scene-level clustering and $k$-NN. The task dependence runs in both directions, since object-level separability measured on separate object-crop benchmarks does not reproduce the scene-level ordering. The representation behaviour of RS foundation models therefore cannot be inferred from domain proximity or from fine-tuned accuracy alone.",
    "Across 32 backbones and 12 RS datasets, model-family identity absorbs essentially all of the between-backbone variation, since the checkpoint-within-family component is negligible, while the variation that a backbone shows across benchmarks is several times larger than the variation between families. After family-aware inference, no paradigm-level difference in PCA variance concentration is detected. Two RS-specialized encoders illustrate how far geometry can diverge from downstream behaviour: GFM concentrates variance in a few directions while its measured cross-dataset distance stays short, whereas the MTP pair shows only ordinary concentration yet ranks second among the nine groups on both scene-level clustering and $k$-NN. The task dependence runs in both directions, since object-level retrieval exceeds a class-frequency-matched chance level by 0.03 to 0.36 in mAP across the nine groups and does not reproduce the scene-level ordering. The representation behaviour of RS foundation models therefore cannot be inferred from domain proximity or from fine-tuned accuracy alone.")

add("contrib/decoupling",
    "and no single geometric descriptor reproduces the ranking of scene-level or object-level scores in this collection.",
    "and at the model level no geometric descriptor accounts for more than about one third of the rank variance of a scene-level or object-level score, so a single geometric reading is not a substitute for task evaluation.")

# ---------------------------------------------------------------- Sec. 3.2
add("S3.2/normalised-frechet",
    "The association between $\\overline{d^2_{\\text{Fr\\'echet}}}$ and $d_{\\text{feat}}$ is not monotone (Spearman $\\rho=0.23$, $p=0.21$, $n=32$), and normalizing by $d_{\\text{feat}}$ does not change the ranking of the leading models: GFM-SwinB, MTP-ViT-L and MTP-ViT-B remain the three largest values (2.72, 2.69 and 2.63 against 0.82 for the next model), and within the eleven backbones of dimension 768 the GFM and MTP-ViT-B values rank first and second (SM~\\suppref{10}).",
    "The association between $\\overline{d^2_{\\text{Fr\\'echet}}}$ and $d_{\\text{feat}}$ is positive but not one-to-one (Spearman $\\rho=0.42$, permutation $p=0.018$, $n=32$), and normalizing by $d_{\\text{feat}}$ reorders the collection substantially rather than confirming the raw ranking: the rank correlation between the raw and the normalized values is $0.83$, single checkpoints move by up to eleven positions, and the three largest normalized values belong to RSP-Swin-T (0.816), EVA-02-L (0.771) and SelectiveMAE-ViT-L-13M (0.747), with MTP-ViT-B fourth (0.745) and GFM twenty-ninth (0.362). Within the eleven backbones of dimension 768 the raw values of RSP-Swin-T and MTP-ViT-B rank first and second, so the ordering of the small-model subset is not an artefact of dimension, but the collection-wide ordering is not dimension-free (SM~\\suppref{10}). The squared distance is therefore reported unnormalized, as a descriptive quantity of the reported protocol, and no ranking claim is attached to its dimension-normalized form.")

add("S3.2/dc-energy",
    "against 0.03 for DINOv3-B and 1.05 for GFM, and the Spearman correlation between DC energy and $LC$ is $\\rho=0.887$ over the 32 models.",
    "against 0.03 for DINOv3-B, and the Spearman correlation between DC energy and $LC$ is $\\rho=0.887$ over the 32 models.")

# ---------------------------------------------------------------- Sec. 3.3
add("S3.3/cka-definition",
    "\\begin{equation}\n\t\\text{HSIC}(X, Y) = \\frac{1}{(N-1)^2}\\text{tr}(\\tilde{X}\\tilde{X}^T\\tilde{Y}\\tilde{Y}^T)\n\\end{equation}\nwhere $\\tilde{X}$ is the row-centered matrix and $\\text{tr}(\\cdot)$ is the matrix trace operator, with $\\text{CKA}\\in[0,1]$ and 1 indicating linear equivalence. Cross-model CKA computes the CKA matrix between model pairs on the same dataset, revealing the clustering structure of representational spaces, and is applied here to the raw feature matrices of a single dataset, on a subsample of 2{,}000 images drawn once per dataset so that every model pair shares the same rows; lowering the subsample to 500 images moves the block means by less than 0.03, which is smaller than every between-tier gap reported in Table~\\ref{tab:cka_tiers}. Because CKA requires row-wise sample correspondence between the two input matrices, it is restricted to same-image-set comparisons; for cross-dataset distribution comparison, the Fr\\'echet distance is used instead, since CKA values computed across disjoint datasets without semantically paired samples are not interpretable as representational similarity.",
    "\\begin{equation}\n\t\\text{HSIC}(X, Y) = \\frac{1}{(N-1)^2}\\text{tr}(\\tilde{X}\\tilde{X}^T\\tilde{Y}\\tilde{Y}^T),\n\t\\qquad \\tilde{X} = H_N X,\\quad H_N = I_N - \\tfrac{1}{N}\\mathbf{1}_N\\mathbf{1}_N^{\\top}\n\\end{equation}\nwhere $H_N$ centres each feature column across the $N$ samples, so $\\tilde{X}$ is the sample-centred, not the per-sample-centred, feature matrix, and $\\text{tr}(\\cdot)$ is the matrix trace operator, with $\\text{CKA}\\in[0,1]$ and 1 indicating linear equivalence. Cross-model CKA computes the CKA matrix between model pairs on the same dataset, revealing the clustering structure of representational spaces, and is applied here to the raw feature matrices of a single dataset, that is to the per-image L2-normalised features of Section~\\ref{sec:preprocessing_pipeline} without any per-dimension $z$-scoring, on a subsample of 2{,}000 images drawn once per dataset so that every model pair shares the same rows. The two operators are not interchangeable: centring each sample vector across its own feature dimensions instead of across samples drives every pair towards 0.96-0.99 and carries no cross-model information, and the matrices reported here use $H_NX$ (SM~\\suppref{12}). The $z$-scored variant differs from the reported one by up to 0.10 in block-mean CKA and is not reported. Lowering the subsample to 500 images moves the block means by less than 0.03, which is smaller than every between-tier gap reported in Table~\\ref{tab:cka_tiers}. Because CKA requires row-wise sample correspondence between the two input matrices, it is restricted to same-image-set comparisons; for cross-dataset distribution comparison, the Fr\\'echet distance is used instead, and no cross-dataset CKA is reported, since a value computed on two disjoint samples without semantically paired rows is not a similarity between representations.")

add("S3.3/cutpoints",
    "Both axes are continuous. The cut-points are fixed at $\\bar{R}_3=0.28$ and $\\overline{d^2_{\\text{Fr\\'echet}}}=670$ for this collection, chosen to separate the concentrated cases from the remaining models; they are not distribution quantiles, since the upper tertiles of the per-model means are $0.262$ and $632$, and they are not transferable thresholds.",
    "Both axes are continuous. The cut-points are fixed at $\\bar{R}_3=0.28$ and $\\overline{d^2_{\\text{Fr\\'echet}}}=670$ for this collection, chosen after inspecting the same 32 checkpoints to separate the concentrated cases from the remaining models; they are therefore post hoc reference lines of this collection and not a rule validated on an independent model set. They are not distribution quantiles either, since the upper tertiles of the per-model means are $0.262$ and $632$, and they are not transferable thresholds. The cell names are descriptive annotations of positions in a two-dimensional metric space and are not read as mechanism labels: a low measured distance does not certify semantic agreement, and the word \\emph{masked} records that the distance is short, not that a masking mechanism has been identified.")

# ---------------------------------------------------------------- Sec. 3.4.4
add("S3.4.4/retrieval-protocol",
    "Instances sharing a source image are not explicitly excluded, so the separation of source scenes between gallery and query is inherited from the dataset rather than enforced by the protocol. When a source image contains several instances of the same class, each instance is scored separately and contributes an independent query. Recall@$k$ and mean average precision (mAP) are computed per query instance and then averaged. Because the gallery class distribution is strongly skewed on several detection datasets, the mAP of a randomly ordered ranking is far above zero there. A class-distribution-matched random baseline is not tabulated in this study, so the retrieval and distance-ratio values of Table~\\ref{tab:fisher} are reported as descriptive scores of the evaluated protocol rather than as gains over chance.",
    "Instances sharing a source image are not excluded from the gallery, so the separation of source scenes between gallery and query is inherited from the dataset rather than enforced by the protocol. The size of that overlap is measurable from the crop file names, which carry a source-image identifier, and it is reported with the results: the share of query instances whose class has at least one same-source instance in the gallery ranges from 0.09 to 0.91 across the six detection datasets (SM~\\suppref{13}). When a source image contains several instances of the same class, each instance is scored separately and contributes an independent query. Recall@$k$ and mean average precision (mAP) are computed per query instance and then averaged. Because the gallery class distribution is strongly skewed on several detection datasets, a random ranking reaches a high score there; the score of a uniformly random ranking is therefore computed per dataset from the gallery class frequencies, ranges from 0.08 to 0.90 in mAP, and is reported next to the measured values, so that the retrieval results of Table~\\ref{tab:fisher} are read as excess over chance rather than as raw magnitudes.")

# ---------------------------------------------------------------- Table 5
add("tab5/cov",
    "\t\tSup(RS-MTP) & 2 & 0.141 & 0.286 & 0.003 & 4.239 & 28.66 & 627.8 \\\\",
    "\t\tSup(RS-MTP) & 2 & 0.141 & 0.286 & 0.002 & 4.239 & 28.66 & 627.8 \\\\")

# ---------------------------------------------------------------- Table 6
add("tab6/caption",
    "\t\\caption{Anchor-model coordinates for the diagnostic cells (per-model means over the six image-level classification datasets). All values are per model and need not coincide with the group means of Table~\\ref{tab:pca}; source tables are in SM~\\suppref{10}-\\suppref{13.1}. The three RSP, Sentinel2, GFM and ConvNeXt anchors keep their cell over the full cut-point sweep, whereas the MTP and DINOv3 anchors are cut-point sensitive and are listed for reference.}",
    "\t\\caption{Anchor-model coordinates for the diagnostic cells (per-model means over the six image-level classification datasets). All values are per model and need not coincide with the group means of Table~\\ref{tab:pca}; source tables are in SM~\\suppref{10}-\\suppref{13.1}. The spectral-energy descriptors are not listed here, because they enter no diagnostic criterion of the benchmark; their exploratory values, including those of the three re-extracted checkpoints, are in SM~\\suppref{11}. NMI is the clustering agreement of the six-dataset mean. The three RSP, Sentinel2, GFM and ConvNeXt anchors keep their cell over the full cut-point sweep, whereas the MTP and DINOv3 anchors are cut-point sensitive and are listed for reference.}")

add("tab6/body",
    "\t\\setlength{\\tabcolsep}{3pt}\n\t\\begin{tabular}{@{}lcccccc@{}}\n\t\t\\toprule\n\t\tAnchor model & $\\overline{d_{\\text{Fr\\'echet}}^2}$ & $\\bar{R}_3$ & $\\overline{LC}$ & $\\bar{H}_{\\text{spec}}$ & NMI & Diagnostic cell \\\\\n\t\t\\midrule\n\t\tRSP-ViTAEv2-S & 221.6 & 0.160 & 0.270 & 0.995 & 0.704 & 1a benign \\\\\n\t\tRSP-ResNet-50 & 213.0 & 0.136 & 0.981 & 0.072 & 0.220 & 1b degenerate benign \\\\\n\t\tSentinel2-SwinB-MI & 291.8 & 0.401 & 0.960 & 0.147 & 0.055 & 2 masked concentration \\\\\n\t\tGFM-SwinB & 278.0 & 0.811 & 0.346 & 0.975 & 0.305 & 2 masked concentration \\\\\n\t\tMTP-ViT-B & 572.2 & 0.285 & 0.978 & 0.093 & 0.695 & 2 masked concentration \\\\\n\t\tFacebook-Convnext-Large & 1023.5 & 0.203 & 0.283 & 0.988 & 0.660 & normal cross-dataset shift \\\\\n\t\tDINOv3-B  & 452.1 & 0.250 & 0.297 & 0.995 & 0.734 & unassigned \\\\\n\t    DINOv3-L & 635.3 & 0.241 & 0.282 & 0.998 & 0.753 & unassigned \\\\\n\t\t\\bottomrule\n\t\\end{tabular}",
    "\t\\footnotesize\n\t\\setlength{\\tabcolsep}{4pt}\n\t\\begin{tabular}{@{}lcccc@{}}\n\t\t\\toprule\n\t\tAnchor model & $\\overline{d_{\\text{Fr\\'echet}}^2}$ & $\\bar{R}_3$ & NMI & Diagnostic cell \\\\\n\t\t\\midrule\n\t\tRSP-ViTAEv2-S & 221.6 & 0.160 & 0.704 & 1a benign \\\\\n\t\tRSP-ResNet-50 & 213.0 & 0.136 & 0.220 & 1b degenerate benign \\\\\n\t\tSentinel2-SwinB-MI & 291.8 & 0.401 & 0.055 & 2 masked concentration \\\\\n\t\tGFM-SwinB & 278.0 & 0.811 & 0.305 & 2 masked concentration \\\\\n\t\tMTP-ViT-B & 572.2 & 0.285 & 0.695 & 2 masked concentration \\\\\n\t\tFacebook-Convnext-Large & 1023.5 & 0.203 & 0.660 & normal cross-dataset shift \\\\\n\t\tDINOv3-B  & 452.1 & 0.250 & 0.734 & unassigned \\\\\n\t    DINOv3-L & 635.3 & 0.241 & 0.753 & unassigned \\\\\n\t\t\\bottomrule\n\t\\end{tabular}")

# ---------------------------------------------------------------- Sec. 5.1.2 / CKA tier / 5.3 / Table 9
add("S5.1.2/sep-caveat",
    "These positions are not stable under a permutation of feature coordinates, and the correlation between DC energy and $\\overline{LC}$ ($\\rho=0.887$ over the 32 models) accounts for the ordering of the extreme cases.",
    "These positions are not stable under a permutation of feature coordinates, and the correlation between DC energy and $\\overline{LC}$ ($\\rho=0.887$ over the 32 models) accounts for the ordering of the extreme cases. The SEP values of the three re-extracted checkpoints are those of the archived extraction, because the spectral profile was not recomputed after the weight-loading correction; they are printed in SM~\\suppref{11} with a superseded mark, and no conclusion of this paper rests on the SEP position of GFM or MTP.")

add("tab8/tier3-reading",
    "\t\t3 & DINOv3-L $\\leftrightarrow$ L-sat (single pair, D1) & 0.761 & domain-associated contrast \\\\",
    "\t\t3 & DINOv3-L $\\leftrightarrow$ L-sat (single pair, D1) & 0.761 & highest cross-domain similarity in the collection \\\\")

add("S5.2/tier3-text",
    "\\textbf{Third tier.} Across a domain boundary the largest similarity in the collection is the D1 pair, the two DINOv3-L/16 checkpoints pretrained on LVD-1689M and on sat493M, which reach a CKA of 0.761 on the DINOv3 backbone (Table~\\ref{tab:cka_tiers}). This is consistent with the PCA domain-associated contrast reported in Fig.~\\ref{fig:domain_delta}: changing the pre-training domain moves the representation further than changing the pre-training paradigm within a domain.",
    "\\textbf{Third tier.} Across a domain boundary the largest similarity in the collection is the D1 pair, the two DINOv3-L/16 checkpoints pretrained on LVD-1689M and on sat493M, which reach a CKA of 0.761 on the DINOv3 backbone (Table~\\ref{tab:cka_tiers}). The value is reported as a number and is not read as a direction of representational change: a high CKA says that the two representations stay similar, and the highest cross-domain similarity in a collection says nothing on its own about whether a change of pre-training domain moves a representation further or less far than a change of paradigm, because the comparison would need a matched cross-paradigm pair on the same backbone, which this collection does not contain.")

add("S5.3/object-level",
    "At the object level, the distance ratio and image retrieval describe a different ordering from the scene-level results (Table~\\ref{tab:fisher}). The two most PC-concentrated groups do not share a scene-level fate: GFM sits in the lower third on scene-level clustering while Sup(RS-MTP) ranks second, yet both reach distance ratios at or above the nine-group mean of 0.553 (GFM 0.578, Sup(RS-MTP) 0.651) when averaged over the six object-detection datasets. The separation among groups on the distance ratio and retrieval mAP is narrower than on scene-level $k$-NN accuracy. These protocols differ from the scene-level protocols in dataset, sampling unit, and object scale, so the contrast describes two evaluation regimes rather than a selective preservation of object information against a selective loss of scene layout.",
    "At the object level, the distance ratio and image retrieval are read against the score that a random ranking attains at the same gallery class frequencies, because that score is far from zero on several detection datasets (Table~\\ref{tab:fisher}, baseline column, and SM~\\suppref{13}). The baseline ranges from 0.078 on TGRS-HRRSD to 0.897 on UAVDT, where three classes of strongly unequal frequency make a random ranking almost always correct, and its unweighted mean over the six datasets is 0.390. Measured against that reference the ordering of the groups changes: SS-Disc(N) exceeds chance by 0.357 in mAP, the four mainstream RS and aerial groups by 0.090 to 0.279, and the two RS-specialized groups by 0.056 (GFM) and 0.077 (the MTP pair), so the separation that looks wide in the raw column is mostly a difference in how far each group rises above an identical chance floor. The same-source share of the query set is also large, 0.09 to 0.91 depending on the dataset, so an instance of the same source scene can appear in both gallery and query and the reported scores inherit that overlap rather than excluding it. These two properties of the protocol, together with the difference in dataset, sampling unit and object scale between the object and scene protocols, mean that the object-level and scene-level orderings describe two evaluation regimes and are not a selective preservation of object information against a selective loss of scene layout.")

add("tab9/excess",
    "\t\\caption{Object-level frozen-feature metrics by Paradigm$\\times$Domain group (mean over six object-detection datasets; distance ratios are computed on the validation split, with the training split retained in the source CSV); mAP denotes retrieval mean average precision. Coinciding entries across rows (e.g., 0.591, 0.614, and 0.748) were verified against the per-model CSVs (SM~\\suppref{13}) and are independent values.}\n\t\\label{tab:fisher}\n\t\\small\n\t\\setlength{\\tabcolsep}{5pt}\n\t\\begin{tabular}{@{}lccc@{}}\n\t\t\\toprule\n\t\tParadigm$\\times$Domain & Distance ratio & Recall@1 & mAP \\\\\n\t\t\\midrule\n\t\tSS-Disc(N) & 0.748 & 0.911 & 0.748 \\\\\n\t\tSup(RS-MTP) & 0.651 & 0.614 & 0.468 \\\\\n\t\tMIM(RS) & 0.625 & 0.867 & 0.591 \\\\\n\t\tMIM(N) & 0.619 & 0.878 & 0.643 \\\\\n\t\tMIM(RS-GFM) & 0.578 & 0.546 & 0.446 \\\\\n\t\tSS-Disc(RS) & 0.547 & 0.785 & 0.591 \\\\\n\t\tSup(N) & 0.536 & 0.893 & 0.670 \\\\\n\t\tSup(Aer) & 0.414 & 0.696 & 0.480 \\\\\n\t\tSup(RS) & 0.260 & 0.614 & 0.421 \\\\\n\t\t\\bottomrule\n\t\\end{tabular}",
    "\t\\caption{Object-level frozen-feature metrics by Paradigm$\\times$Domain group (mean over six object-detection datasets; distance ratios are computed on the validation split, with the training split retained in the source CSV); mAP denotes retrieval mean average precision and the last column is mAP minus the class-frequency-matched random baseline of each dataset, averaged over the same six datasets (baseline mean 0.390; per-dataset values in SM~\\suppref{13}). Coinciding entries across rows (e.g., 0.591, 0.614, and 0.748) were verified against the per-model CSVs (SM~\\suppref{13}) and are independent values. $^{\\dagger}$The object-crop features of GFM-SwinB and of the two MTP checkpoints were extracted before the weight-loading correction; their three entries are reproduced for completeness, are not certified against the corrected release, and support no statement in the text (SM~\\suppref{13}).}\n\t\\label{tab:fisher}\n\t\\small\n\t\\setlength{\\tabcolsep}{4pt}\n\t\\begin{tabular}{@{}lcccc@{}}\n\t\t\\toprule\n\t\tParadigm$\\times$Domain & Distance ratio & Recall@1 & mAP & mAP excess \\\\\n\t\t\\midrule\n\t\tSS-Disc(N) & 0.748 & 0.911 & 0.748 & $+$0.357 \\\\\n\t\tSup(RS-MTP)$^{\\dagger}$ & 0.651 & 0.614 & 0.468 & $+$0.077 \\\\\n\t\tMIM(RS) & 0.625 & 0.867 & 0.591 & $+$0.201 \\\\\n\t\tMIM(N) & 0.619 & 0.878 & 0.643 & $+$0.252 \\\\\n\t\tMIM(RS-GFM)$^{\\dagger}$ & 0.578 & 0.546 & 0.446 & $+$0.056 \\\\\n\t\tSS-Disc(RS) & 0.547 & 0.785 & 0.591 & $+$0.201 \\\\\n\t\tSup(N) & 0.536 & 0.893 & 0.670 & $+$0.279 \\\\\n\t\tSup(Aer) & 0.414 & 0.696 & 0.480 & $+$0.089 \\\\\n\t\tSup(RS) & 0.260 & 0.614 & 0.421 & $+$0.030 \\\\\n\t\t\\bottomrule\n\t\\end{tabular}")

# ---------------------------------------------------------------- Sec. 4.5
add("S4.5/stat-methods",
    "Mixed-effects variance decomposition is fitted as $Y_{md} = \\beta_0 + \\beta_{\\text{paradigm}} + \\beta_{\\text{domain}} + \\beta_{\\text{dataset}} + u_{f(m)} + \\varepsilon_{md}$, with $u_{f}\\sim\\mathcal N(0,\\sigma^2_{u})$ a random intercept for the family $f(m)$ of model $m$, and the intraclass correlation is reported as $\\mathrm{ICC}=\\sigma^2_{u}/(\\sigma^2_{u}+\\sigma^2_{\\varepsilon})$. The paradigm, domain, and family percentages in SM~\\suppref{18b} come from a separate Type-II analysis of variance that enters family, paradigm, domain, and dataset as fixed factors. Those percentages are partial sums-of-squares shares of the same total. They are neither additive nor mutually exclusive, so they are reported individually and are not summed or ranked. Because each backbone contributes six rows, the six observations of one model are not independent, and the decomposition contains a random intercept for family only, so part of the within-family correlation is absorbed by the residual term; a nested specification with an additional model-level random intercept would be the appropriate next step once the collection contains more checkpoints per family.",
    "The decomposition is therefore nested at three levels, $Y_{md} = \\mu + a_{f(m)} + b_{m} + e_{md}$, with $a_f\\sim\\mathcal N(0,\\sigma^2_{a})$ the family term, $b_m\\sim\\mathcal N(0,\\sigma^2_{b})$ the checkpoint within its family, and $e_{md}$ the residual at the level of one backbone evaluated on one benchmark. The three components are estimated by the moment estimator for a balanced nested design, $\\hat\\sigma^2_{e}=\\mathrm{MS}_{e}$, $\\hat\\sigma^2_{b}=(\\mathrm{MS}_{m\\mid f}-\\mathrm{MS}_{e})/n_{d}$ and $\\hat\\sigma^2_{a}=(\\mathrm{MS}_{f}-\\mathrm{MS}_{m\\mid f})/(n_{d}n_{f})$, and are reported as intraclass correlations $\\sigma^2_{k}/(\\sigma^2_{a}+\\sigma^2_{b}+\\sigma^2_{e})$. The level-three term contains both the benchmark main effect and the backbone-by-benchmark interaction, because every backbone is evaluated on the same six benchmarks and the two cannot be separated without replication within a benchmark. Precision is reported as the range of the family ICC over leave-one-family-out refits. The family, paradigm and domain percentages in SM~\\suppref{18b} come from a separate Type-II analysis of variance that enters them as fixed factors. Those percentages are partial sums-of-squares shares of the same total; they are neither additive nor mutually exclusive, and because every family lies inside one paradigm, the paradigm, domain and interaction shares become non-identifiable once the family term enters, which is reported as non-identifiability rather than as absence of a paradigm contrast.")

add("S4.5/path-unit",
    "Cluster-robust path analysis decomposes a paradigm-to-downstream association into a paradigm-to-metric path and a metric-to-downstream path, with standard errors clustered at the family level and the residual direct path retained.",
    "The association decomposition is fitted entirely at model level, so that its two paths share an analysis unit, and is repeated entirely at cell level with standard errors clustered at the backbone level; the two are reported separately and are never composed, because a model-level paradigm-to-metric path and a cell-level metric-to-downstream path have no common unit.")

# ---------------------------------------------------------------- Sec. 5.4 / 5.7
add("S5.4/opening",
    "Fig.~\\ref{fig:layer} plots the normalized-depth trajectories of five representative backbones spanning the identified paradigms and geometric regimes; the Swin-based GFM is admitted here as a cross-paradigm concentrated-spectrum reference, and its four native stages are compared with the normalized ViT depths as a stage-wise qualitative contrast rather than placed on a shared depth coordinate.",
    "Fig.~\\ref{fig:layer} plots the normalized-depth trajectories of five representative backbones spanning the identified paradigms and geometric regimes; the Swin-based GFM is drawn as a stage-wise geometric reference rather than placed on a shared depth coordinate, and because its multi-scale features predate the weight-loading correction its curve is not read in the text. The depth statements below therefore cover the DINOv3 and SelectiveMAE families, whose features are unaffected by that correction.")

add("S5.4/gfm-interpretation",
    "In contrast, GFM remains near the floor of the $k$-NN and NMI panels at every depth, with its $k$-NN accuracy falling monotonically with depth, an inversion of the standard shallow-to-deep ordering. The two MTP checkpoints are not interpreted on this axis: their per-layer curves were computed before the feature extraction was repeated, and their final-layer scores in Table~\\ref{tab:cluster} are far above the level shown for them in Fig.~\\ref{fig:layer}, so the depth statement of this subsection is restricted to the GFM and DINOv3 cases. This inverted signature is consistent with the interpretation that the PCA variance concentration diagnosed in Section~\\ref{sec:compgeom} is a global structural property rather than a layer-local artifact, and it motivates,",
    "The GFM and MTP checkpoints are not interpreted on this axis: their per-layer curves were computed before the feature extraction was repeated, so any depth statement about them would mix two feature versions, and the final-layer scores of GFM and MTP in Table~\\ref{tab:cluster} are not comparable with the level shown for them in Fig.~\\ref{fig:layer}. The depth statement of this subsection is therefore restricted to the DINOv3 and SelectiveMAE families, whose features are unaffected by the correction, and the per-layer tables of SM~\\suppref{14b} mark the three re-extracted checkpoints as superseded. For the families that are interpretable, the depth evidence alone does not establish whether the PCA variance concentration diagnosed in Section~\\ref{sec:compgeom} is a global structural property or a layer-local artefact. It motivates,")

add("fig9/caption",
    "The left panel shows $\\bar{R}_3$, the middle panel NMI, and the right panel $k$-NN Top-1.}",
    "The left panel shows $\\bar{R}_3$, the middle panel NMI, and the right panel $k$-NN Top-1. The GFM curve, drawn from its four Swin stages, predates the weight-loading correction and is shown for reference only.}")

add("S5.7/layerwise-summary",
    "so the relation between $\\bar{R}_3$ and downstream quality is depth-dependent within a single checkpoint, and the GFM curve declines monotonically with depth.",
    "so the relation between $\\bar{R}_3$ and downstream quality is depth-dependent within a single checkpoint; the depth evidence covers the DINOv3 and SelectiveMAE families, and the GFM and MTP per-layer curves are excluded because they predate the weight-loading correction.")

# ---------------------------------------------------------------- Sec. 6.1
add("S6.1/pvalue",
    "gives $\\rho = +0.05$ ($p=0.78$) between $H_{\\text{var}}$ and $d^2_{\\text{Fr\\'echet}}$",
    "gives $\\rho = +0.05$ (permutation $p=0.77$) between $H_{\\text{var}}$ and $d^2_{\\text{Fr\\'echet}}$")

# ---------------------------------------------------------------- Sec. 6.2 (new)
add("S6.2/model-level-table",
    "\\subsection{Mutual-information association decomposition and robustness}",
    """\\subsection{Model-level association between geometry and task scores}
\\label{sec:model_assoc}

The claim that no single geometric descriptor reproduces the downstream ordering needs a direct model-level test rather than an inference from the correlation matrix of the geometric metrics among themselves. Table~\\ref{tab:model_assoc} therefore correlates each per-model geometric descriptor with each per-model task score across the 32 backbones. Scene and object scores form two separate blocks, because they come from different datasets, different sampling units and different tasks, and each block carries its own Benjamini-Hochberg correction over its twelve pairs.

\\begin{table}[t]
\t\\centering
\t\\caption{Model-level Spearman association between the four geometric descriptors and five task scores across the 32 backbones ($\\rho$ with the Benjamini-Hochberg $q$ of its own block in parentheses). The scene block aggregates the six image-level classification datasets and is corrected over twelve pairs; the object block aggregates the six object-detection datasets and is corrected over twelve pairs. The two blocks are not pooled. Full intervals and the per-dataset ranges are in SM~\\suppref{20}.}
\t\\label{tab:model_assoc}
\t\\small
\t\\setlength{\\tabcolsep}{4pt}
\t\\begin{tabular}{@{}lccccc@{}}
\t\t\\toprule
\t\t& \\multicolumn{2}{c}{Scene level} & \\multicolumn{3}{c}{Object level} \\\\
\t\t\\cmidrule(lr){2-3}\\cmidrule(lr){4-6}
\t\tDescriptor & NMI & $k$-NN Top-1 & Distance ratio & Recall@1 & mAP \\\\
\t\t\\midrule
\t\t$R_1$ & $-$0.51 (0.012) & $-$0.36 (0.061) & 0.19 (0.296) & $-$0.37 (0.050) & $-$0.49 (0.016) \\\\
\t\t$R_3$ & $-$0.53 (0.012) & $-$0.37 (0.061) & 0.24 (0.202) & $-$0.45 (0.020) & $-$0.49 (0.016) \\\\
\t\t$H_{\\text{var}}$ & 0.53 (0.012) & 0.36 (0.062) & $-$0.37 (0.049) & 0.59 (0.005) & 0.48 (0.016) \\\\
\t\t$d^2_{\\text{Fr\\'echet}}$ & 0.39 (0.053) & 0.44 (0.025) & 0.47 (0.018) & 0.45 (0.020) & 0.33 (0.083) \\\\
\t\t\\bottomrule
\t\\end{tabular}
\\end{table}

Three readings follow. First, the strongest association in the table is $H_{\\text{var}}$ against retrieval Recall@1 at $\\rho=0.59$, so no descriptor accounts for more than about one third of the rank variance of any score, and none of them reproduces a downstream ordering. Second, the descriptors are not interchangeable: $R_1$, $R_3$ and $H_{\\text{var}}$ are close to a single concentration axis (Table~\\ref{tab:model_assoc} and Fig.~\\ref{fig:spearman}), whereas $d^2_{\\text{Fr\\'echet}}$ is nearly uncorrelated with all three ($\\rho=0.02$ to $0.06$), so the collection is organized along two roughly independent axes and each of them alone leaves most of the downstream variation unexplained. Third, the distance ratio is the weakest of the object-level summaries: its association with the geometric descriptors changes sign across the six detection datasets for $R_1$, $R_3$ and $H_{\\text{var}}$, whereas the retrieval scores keep their sign in every dataset (SM~\\suppref{20}). The distance-ratio column is therefore reported as a descriptive score of the cropping protocol and not as a separability measure that ranks backbones.

\\subsection{Mutual-information association decomposition and robustness}""")

# ---------------------------------------------------------------- Sec. 6.3 (path)
add("S6.3/path-text",
    "A cluster-robust path analysis~\\citep{o68} (Fig.~\\ref{fig:mediation}) decomposes the paradigm-to-downstream association into paradigm-to-metric ($a$) and metric-to-downstream ($b$) paths. Controlling for paradigm, $\\bar{R}_3$ remains significantly associated with both $k$-NN top-1 ($k=1$) and NMI, and incorporating $\\bar{R}_3$ into a paradigm-only regression substantially increases the explained variance for both downstream metrics. The corresponding paradigm-to-$\\bar{R}_3$ path is, however, not significant (SS-Disc, $a=-0.075$, $p=0.277$; MIM, $a=-0.012$, $p=0.866$), so $\\bar{R}_3$ cannot be claimed as a mediator~\\citep{o65} of the paradigm-associated contrast; none of the paradigm-to-metric paths reaches significance, with MIM-to-$R_{\\text{mean}}$ the closest to the threshold ($a=-2.144$, $p=0.066$) and SS-Disc-to-$H_{\\text{var}}$ far from it ($a=+0.049$, $p=0.889$; SM~\\suppref{31}). These results therefore describe conditional associations rather than a confirmed mediation pathway~\\citep{o67}, as unobserved confounders such as training-data scale remain uncontrolled (SM~\\suppref{31}).",
    "The association decomposition is fitted twice, once entirely at model level ($n=32$) and once entirely at cell level ($n=192$, standard errors clustered on the 32 backbones), because the two paths of a single decomposition have to share an analysis unit and the earlier version of this analysis mixed a model-level first path with a cell-level second path (Fig.~\\ref{fig:mediation}). At model level, controlling for paradigm, $\\bar{R}_3$ is associated with clustering NMI ($b=-0.92$, $p=0.001$, family-block 95\\% CI $[-2.92,-0.42]$) and with $k$-NN Top-1 ($b=-121.6$, $p<0.001$, CI $[-327,-48]$), and the paradigm-to-$\\bar{R}_3$ path is not significant (SS-Disc versus the reference paradigm, $a=+0.080$, $p=0.17$). At cell level with family-clustered standard errors the same second path is $b=-0.76$ for NMI ($p<10^{-4}$) and $b=-92.8$ for $k$-NN Top-1 ($p<10^{-6}$). Because the first path fails at every unit, $\\bar{R}_3$ cannot be claimed as a mediator~\\citep{o65} of the paradigm-associated contrast, and SS-Disc-to-$H_{\\text{var}}$ is far from the threshold ($a=+0.049$, $p=0.889$; SM~\\suppref{31}). The two units are reported side by side and are not composed into a single mediated effect: the numbers above describe conditional associations within one unit each, not a pathway~\\citep{o67}, and unobserved confounders such as training-data scale remain uncontrolled (SM~\\suppref{31}).")

add("fig14/caption",
    "\\caption{Association decomposition of the paradigm-to-downstream relationship. The diagram shows the paradigm-to-metric ($a$) path and the metric-to-downstream ($b$) path with standardized coefficients and the residual direct path $c'$; the $\\bar{R}_3$ $a$-path is not significant (SM~\\suppref{31}), so the diagram is an associational decomposition rather than a confirmed mediation model.}",
    "\\caption{Association decomposition of the paradigm-to-downstream relationship, fitted at model level so that both paths share one analysis unit. The diagram shows the paradigm-to-metric ($a$) path and the metric-to-downstream ($b$) path with standardized coefficients; the $\\bar{R}_3$ $a$-path is not significant (SM~\\suppref{31}), so the diagram is an associational decomposition rather than a confirmed mediation model, and its residual direct path is not interpreted.}")

# ---------------------------------------------------------------- Sec. 7
add("S7.1/downstream",
    "whereas the MTP pair reaches 0.695 and 92.2\\% and therefore does not share that weakness; the two do retain non-zero distance ratios and retrieval scores on object crops. Because the scene-level and object-level protocols use different datasets and different input units, the contrast does not establish which information is preserved in the representation. It does indicate that a low scene-level score does not by itself imply that object crops are inseparable.",
    "whereas the MTP pair reaches 0.695 and 92.2\\% and therefore does not share that weakness. Their object-level scores are the two weakest in the collection once the class-frequency baseline is removed (0.056 and 0.077 above chance in mAP, against 0.357 for the strongest group and 0.030 for the two Sentinel2 checkpoints), but the object-crop features of these three checkpoints were extracted before the weight-loading correction, so the entries are printed for completeness and no claim about object-level separability is made for them here. Because the scene-level and object-level protocols use different datasets and different input units, the contrast cannot in any case establish which information a representation preserves.")

add("S7.3/family-shares",
    "In the descriptive full-set decomposition (SM~\\suppref{18b}), family accounts for the largest partial share of every metric, between 40\\% and 86\\% depending on the specification, while the paradigm share stays between 2\\% and 23\\%; these shares are not inferential estimates. The domain share is not identified: for $R_1$ and $R_3$ it falls from 36--42\\% when the paradigm-domain interaction is omitted to 0.2--2.0\\% when the interaction is included, so the domain contrast cannot be separated from the paradigm contrast in this design. These shares are partial sums of squares from a Type-II decomposition, are not additive, and are not ranked against one another.",
    "In the nested variance decomposition over the 30 backbones of the 13 multi-member families (SM~\\suppref{18b}), the family term carries an intraclass correlation of 0.06 for $R_1$, 0.09 for $R_3$ and 0.22 for $H_{\\text{var}}$, the checkpoint-within-family term carries 0.00, 0.00 and 0.05, and the backbone-by-benchmark term carries 0.94, 0.91 and 0.73. Two readings follow. The between-backbone structure is family-level rather than checkpoint-level, because once the family is known the individual checkpoint adds almost nothing. The largest single term, however, is the backbone-by-benchmark term, so which benchmark a backbone is evaluated on contributes more to the spread of these metrics than which family it belongs to, and this is a property of the metric rather than of the backbones. The two single-member families, GFM and SatMAEPP, are excluded from the decomposition because a between-family variance cannot be estimated from one checkpoint; they are also the two most extreme checkpoints in the collection, so the family share reported here is a lower bound for the full set. The corresponding Type-II percentages are partial sums of squares of the same total, are not additive, and are not ranked against one another; because every family lies inside one paradigm, the paradigm, domain and interaction shares become non-identifiable once the family term enters the model, and that is reported as non-identifiability rather than as a small paradigm effect.")

# ---------------------------------------------------------------- Sec. 8
add("S8/para1",
    "Across 32 backbones and 12 RS datasets, model-family identity accounts for a larger descriptive share of the variation in the evaluated metrics than the nominal pre-training paradigm. After family-aware inference, no paradigm-level difference in variance concentration is detected in this collection.",
    "Across 32 backbones and 12 RS datasets, model-family identity absorbs essentially all of the between-backbone variation, since the checkpoint-within-family component is negligible, while the nominal pre-training paradigm adds little. The largest single term of the decomposition is nevertheless the backbone-by-benchmark term, so the choice of evaluation benchmark contributes more to the spread of these metrics than the choice of backbone. After family-aware inference, no paradigm-level difference in variance concentration is detected in this collection.")

add("S8/para2",
    "In the opposite direction, the two MTP checkpoints show near-median concentration while ranking second among the nine groups on both scene-level $k$-NN and clustering NMI, and GFM combines the lowest scene-level clustering with non-zero object-crop separability; because the two protocols use different datasets and different input units, these co-occurrences are not evidence about which information the representation preserves.",
    "In the opposite direction, the two MTP checkpoints show near-median concentration while ranking second among the nine groups on both scene-level $k$-NN and clustering NMI. At model level no geometric descriptor accounts for more than about one third of the rank variance of a downstream score, and the concentration axis and the cross-dataset-distance axis are close to uncorrelated, so the two have to be read jointly and neither substitutes for task evaluation. Object-level retrieval exceeds a class-frequency-matched chance level by 0.03 to 0.36 in mAP depending on the group, so a non-zero retrieval score is not by itself evidence of object-level separability; because the two protocols use different datasets and different input units, these co-occurrences are not evidence about which information the representation preserves.")

# ---------------------------------------------------------------- data availability
add("data-availability",
    "Pre-computed feature matrices and intermediate results are archived under a versioned DOI, and a single-command pipeline regenerates all tables and figures from those archives.",
    "The repository is tagged \\texttt{v1.0-release} at the version that reproduces every table and figure of this article, and that tag accompanies a manifest of per-cell feature-file checksums so that a reader can verify which feature version produced each number.")


# ---------------------------------------------------------------- runner
def sha1_12(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    if not os.path.isfile(TEX):
        raise SystemExit("not found: %s" % TEX)
    txt = open(TEX, "rb").read().decode("utf-8")
    before = sha1_12(TEX)

    todo, already, miss = [], [], []
    for label, old, new in ITEMS:
        # check the revised text first: for append-type edits the new string
        # contains the old one, so testing `old in txt` would re-apply forever
        if new and new != old and new in txt:
            already.append(label)
        elif old in txt:
            todo.append((label, old, new))
        elif new == old:
            already.append(label)
        else:
            miss.append(label)

    print("file      :", TEX)
    print("sha1      :", before, "(%d bytes)" % len(txt.encode("utf-8")))
    print("items     : %d total, %d to apply, %d already, %d missed"
          % (len(ITEMS), len(todo), len(already), len(miss)))
    if miss:
        print("\nMISS (anchor not found -- nothing written):")
        for m in miss:
            print("  -", m)
        return 2
    if already:
        print("\nALREADY:")
        for a in already:
            print("  -", a)
    if args.dry:
        print("\ndry run, no write")
        return 0
    for label, old, new in todo:
        txt = txt.replace(old, new, 1)
        print("  applied", label)
    with open(TEX, "wb") as f:
        f.write(txt.encode("utf-8"))
    after = sha1_12(TEX)
    print("\nsha1      :", after, "(%d bytes)" % os.path.getsize(TEX))
    print("OK" if after != before else "UNCHANGED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

