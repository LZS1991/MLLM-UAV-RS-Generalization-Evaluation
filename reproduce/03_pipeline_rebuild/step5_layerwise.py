# -*- coding: utf-8 -*-
"""Step 5 -- layer-wise evolution of R3 / k-NN / NMI.

Reads the multi-scale (per-stage) feature cache:

    <ms-root>/<dataset>/<model>/<class>/*merged_stage_<s>.npy

and reproduces 08_Step1_layer_depth_effect_analysis.py:
  * all classes concatenated, z-scored once per (model, dataset, stage)
  * R3 = sum of the first three PCA explained-variance ratios
  * k-NN = accuracy of KNeighborsClassifier on a stratified 80/20 split
           (random_state=42), metric euclidean, neighbours given by --knn-k
  * NMI = KMeans(n_clusters = #classes, random_state=42) vs the true labels

The feature cache is not rebuilt here: the repaired checkpoints must be
re-extracted for the multi-scale cache as well, which is a separate GPU job
(00_Step1_VFM_classification_extraction_multi_scale_features.py). If the
repaired stage files are absent this step reports which cells are stale and
still writes a table, with a `source` column marking archived vs repaired.

Outputs
  R19_layerwise.csv        model, dataset, stage, R3, knn_acc, nmi, source
  R20_layerwise_vit.csv    ViT-only subset used by the main-text figure
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# ViT-family backbones that admit normalised-depth comparison in the paper
VIT_LIKE = ("DINOv3-ViT", "RSP-Swin-T", "RSP-VitAEv2-S", "facebook-vit-mae",
            "microsoft-beit", "timm-eva02", "SelectiveMAE-ViT", "google-vit",
            "timm-deit3", "MTP_ViT")

STAGE_RE = re.compile(r"merged_stage_(\d+)")


def stages_of(model_dir):
    found = set()
    for cls in sorted(os.listdir(model_dir)):
        cdir = os.path.join(model_dir, cls)
        if not os.path.isdir(cdir):
            continue
        for f in os.listdir(cdir):
            m = STAGE_RE.search(f)
            if m and f.endswith(".npy"):
                found.add(int(m.group(1)))
    return sorted(found)


def load_stage(model_dir, stage):
    feats, labels = [], []
    li = 0
    for cls in sorted(os.listdir(model_dir)):
        cdir = os.path.join(model_dir, cls)
        if not os.path.isdir(cdir):
            continue
        cand = [f for f in os.listdir(cdir)
                if STAGE_RE.search(f) and int(STAGE_RE.search(f).group(1)) == stage
                and f.endswith(".npy")]
        if not cand:
            continue
        X = np.load(os.path.join(cdir, cand[0]))
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        feats.append(X)
        labels.extend([li] * X.shape[0])
        li += 1
    if not feats:
        return None, None
    return np.concatenate(feats, axis=0), np.asarray(labels)


def metrics(X, y, knn_k):
    from sklearn.decomposition import PCA
    from sklearn.metrics import normalized_mutual_info_score
    from sklearn.cluster import KMeans
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    Xs = StandardScaler().fit_transform(X)
    r3 = float(np.sum(PCA(n_components=3).fit(Xs).explained_variance_ratio_))
    xtr, xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, stratify=y,
                                          random_state=42)
    knn = KNeighborsClassifier(n_neighbors=knn_k).fit(xtr, ytr)
    acc = float(knn.score(xte, yte))
    n_cls = len(np.unique(y))
    pred = KMeans(n_clusters=n_cls, random_state=42, n_init=10).fit_predict(Xs)
    nmi = float(normalized_mutual_info_score(y, pred))
    return r3, acc, nmi


def main():
    ap = C.base_parser("Step 5: layer-wise metrics")
    ap.add_argument("--ms-root", default=None,
                    help="multi-scale feature root; default <cache>/"
                         "00_Step1_VFM_classification_extraction_features_ms")
    ap.add_argument("--repaired-ms-root", default=None,
                    help="optional second multi-scale root, searched first; "
                         "point this at a copy if the re-extraction was written "
                         "elsewhere. There is no default: the archived "
                         "extraction script writes in place.")
    ap.add_argument("--knn-k", type=int, default=5)
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step5 start (knn_k=%d)" % args.knn_k)

    root = args.ms_root or C.default_ms_root()
    roots = [r for r in [args.repaired_ms_root, root] if r]
    C.log("roots: %s" % roots)

    _, models, datasets = C.resolve_common(args)
    rows = []
    for m in models:
        for d in datasets:
            mdir = None
            src = None
            for r in roots:
                cand = os.path.join(r, d, m)
                if os.path.isdir(cand):
                    mdir = cand
                    src = ("repaired"
                           if args.repaired_ms_root and
                           os.path.abspath(r) == os.path.abspath(args.repaired_ms_root)
                           else "archived")
                    break
            if mdir is None:
                C.log("  skip %s | %s (no stage features)" % (m, d))
                continue
            st = stages_of(mdir)
            if not st:
                C.log("  skip %s | %s (no stage files)" % (m, d))
                continue
            for s in st:
                X, y = load_stage(mdir, s)
                if X is None:
                    continue
                r3, acc, nmi = metrics(X, y, args.knn_k)
                rows.append({"model": m, "dataset": d, "stage": s,
                             "group": C.model_group(m),
                             "R3": "%.4f" % r3, "knn_acc": "%.4f" % acc,
                             "NMI": "%.4f" % nmi, "source": src})
                del X
            C.log("  %-26s %-16s stages=%s" % (m, d, st))

    C.write_csv(os.path.join(args.out, "R19_layerwise.csv"), rows)
    vit = [r for r in rows if any(k in r["model"] for k in VIT_LIKE)]
    C.write_csv(os.path.join(args.out, "R20_layerwise_vit.csv"), vit)

    stale = sorted({r["model"] for r in rows
                    if r["model"] in C.REPAIRED and "repaired" not in str(r["source"])})
    if stale:
        C.log("WARNING: layer-wise values for %s still come from the archived "
              "multi-scale cache. Re-extract with "
              "00_Step1_VFM_classification_extraction_multi_scale_features.py "
              "(--repaired-ms-root to point at the new cache)." % stale)
    C.log("step5 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
