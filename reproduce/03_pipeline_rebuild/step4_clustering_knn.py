# -*- coding: utf-8 -*-
"""Step 4 -- scene-level clustering and k-NN classification.

Both protocols are replicated from the archived scripts:

  clustering  07_Step1_K-means_clustering_analysis.py
              z-score -> k-means with k = number of class folders, 5 random
              seeds (torch.randperm init, 300 iterations), NMI / ARI /
              silhouette (silhouette on a seeded 20k subsample)
  k-NN       07_Step2_01_K-NN_non_parametric_feature_discriminability.py
              L2-normalised features, cosine similarity, softmax weights with
              temperature 0.07, StratifiedShuffleSplit(5, test_size=0.3,
              random_state=42), k in {1,5,10,20}

Additions required by the review
  --group-manifest  CSV with columns dataset,path,group. When given, the k-NN
                    protocol is repeated with GroupShuffleSplit so that no
                    source image or region appears in both splits
                    (R18_knn_grouped.csv). Without a manifest the grouped
                    variant is skipped and recorded as such.

Outputs
  R14_clustering.csv  R15_knn.csv  R16_group_clustering.csv  R17_group_knn.csv
  R18_knn_grouped.csv (optional)
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

K_VALUES = [1, 5, 10, 20]
TEMPERATURE = 0.07
N_SPLITS = 5
TEST_SIZE = 0.3
SEED = 42
SIL_SAMPLES = 20000
CLUSTER_SEEDS = 5


# ---------------------------------------------------------------- k-means
def torch_kmeans(X, n_clusters, seed, max_iter=300):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = torch.tensor(X, dtype=torch.float32, device=dev)
    torch.manual_seed(seed)
    idx = torch.randperm(T.size(0))[:n_clusters]
    cent = T[idx].clone()
    for _ in range(max_iter):
        d = torch.cdist(T, cent)
        lab = torch.argmin(d, dim=1)
        oh = torch.nn.functional.one_hot(lab, num_classes=n_clusters).float()
        sizes = oh.sum(dim=0).clamp(min=1)
        new = (oh.t() @ T) / sizes.unsqueeze(1)
        empty = (oh.sum(dim=0) == 0)
        if empty.any():
            new[empty] = cent[empty]
        if torch.allclose(cent, new, atol=1e-6):
            cent = new
            break
        cent = new
    d = torch.cdist(T, cent)
    return torch.argmin(d, dim=1).cpu().numpy()


def silhouette(X, labels, seed):
    from sklearn.metrics import silhouette_score
    n = X.shape[0]
    if len(np.unique(labels)) < 2:
        return float("nan")
    if n > SIL_SAMPLES:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, SIL_SAMPLES, replace=False)
        return float(silhouette_score(X[idx], labels[idx], metric="euclidean"))
    if n > 10000:
        # full silhouette is O(n^2); sample even below the hard cap
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, 10000, replace=False)
        return float(silhouette_score(X[idx], labels[idx], metric="euclidean"))
    return float(silhouette_score(X, labels, metric="euclidean"))


# ---------------------------------------------------------------- k-NN
def knn_predict(train_f, train_y, test_f, k, n_classes):
    import torch
    dev = train_f.device
    sim = torch.mm(test_f, train_f.t())
    topk_sim, topk_idx = sim.topk(k, dim=1)
    w = torch.exp(topk_sim / TEMPERATURE)
    oh = torch.zeros(train_y.size(0), n_classes, device=dev)
    oh.scatter_(1, train_y.unsqueeze(1), 1)
    votes = torch.bmm(w.unsqueeze(1), oh[topk_idx]).squeeze(1)
    pred = votes.argmax(dim=1)
    top5 = votes.topk(min(5, n_classes), dim=1).indices
    return pred, top5


def knn_split(train_f, train_y, test_f, test_y, n_classes):
    import torch
    dev = train_f.device
    out = {}
    for k in K_VALUES:
        preds, top5 = [], []
        for s in range(0, test_f.size(0), 8192):
            e = min(s + 8192, test_f.size(0))
            p, t5 = knn_predict(train_f, train_y, test_f[s:e], k, n_classes)
            preds.append(p)
            top5.append(t5)
        pred = torch.cat(preds)
        t5 = torch.cat(top5)
        acc = (pred == test_y).float().mean().item() * 100
        acc5 = t5.eq(test_y.unsqueeze(1)).any(dim=1).float().mean().item() * 100
        out[k] = (acc, acc5)
    return out


def run_knn(feats, labels, n_classes, splitter):
    import torch
    from sklearn.preprocessing import normalize
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    F = normalize(feats, norm="l2", axis=1)
    acc = {k: [] for k in K_VALUES}
    acc5 = {k: [] for k in K_VALUES}
    for tr, te in splitter:
        trf = torch.tensor(F[tr], dtype=torch.float32, device=dev)
        tef = torch.tensor(F[te], dtype=torch.float32, device=dev)
        trl = torch.tensor(labels[tr], dtype=torch.long, device=dev)
        tel = torch.tensor(labels[te], dtype=torch.long, device=dev)
        res = knn_split(trf, trl, tef, tel, n_classes)
        for k in K_VALUES:
            acc[k].append(res[k][0])
            acc5[k].append(res[k][1])
        del trf, tef, trl, tel
    return ([(k, float(np.mean(acc[k])), float(np.std(acc[k], ddof=1)),
              float(np.mean(acc5[k])), float(np.std(acc5[k], ddof=1))) for k in K_VALUES])


def main():
    ap = C.base_parser("Step 4: clustering + k-NN")
    ap.add_argument("--skip-clustering", action="store_true")
    ap.add_argument("--skip-knn", action="store_true")
    ap.add_argument("--group-manifest", default=None)
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    if not args.dataset_root:
        args.dataset_root = C.default_dataset_root()
    if not os.path.isdir(args.dataset_root or ""):
        print("[step4] dataset root not found: %r" % args.dataset_root)
        print("        set R13_DATASET_DIR or pass --dataset-root")
        return 2
    C.log("step4 start; dataset root = %s" % args.dataset_root)
    feat_dirs, models, datasets = C.resolve_common(args)

    missing = C.check_dataset_root(args.dataset_root, datasets)
    if missing:
        raise SystemExit("dataset folders not found under %s: %s"
                         % (args.dataset_root, missing))

    groups = None
    if args.group_manifest:
        import csv
        with open(args.group_manifest, encoding="utf-8-sig") as f:
            groups = {}
            for r in csv.DictReader(f):
                groups[(r["dataset"], r["path"])] = r["group"]
        C.log("group manifest loaded: %d entries" % len(groups))

    clus_rows, knn_rows, gclus_rows, gknn_rows, grouped_rows = [], [], [], [], []

    for m in models:
        for d in datasets:
            X, p = C.load_features(feat_dirs, m, d)
            if X is None:
                C.log("  skip %s | %s" % (m, d))
                continue
            labels, n_classes = C.folder_labels(os.path.join(args.dataset_root, d))
            if len(labels) != X.shape[0]:
                C.log("  !! label/feature length mismatch %s | %s: %d vs %d -- skipped"
                      % (m, d, len(labels), X.shape[0]))
                continue
            Xz = C.zscore(X)

            if not args.skip_clustering:
                from sklearn.metrics import (normalized_mutual_info_score,
                                             adjusted_rand_score)
                nmis, aris, sils = [], [], []
                for s in range(CLUSTER_SEEDS):
                    pred = torch_kmeans(Xz, n_classes, seed=SEED + s)
                    nmis.append(normalized_mutual_info_score(labels, pred))
                    aris.append(adjusted_rand_score(labels, pred))
                    sils.append(silhouette(Xz, pred, seed=SEED + s))
                clus_rows.append({
                    "model": m, "dataset": d, "group": C.model_group(m),
                    "n_clusters": n_classes, "n_repeats": CLUSTER_SEEDS,
                    "NMI": "%.4f" % float(np.mean(nmis)),
                    "NMI_sd": "%.4f" % float(np.std(nmis, ddof=1)),
                    "ARI": "%.4f" % float(np.mean(aris)),
                    "Silhouette": "%.4f" % float(np.nanmean(sils)),
                    "Sil_sd": "%.4f" % float(np.nanstd(sils, ddof=1))})
                C.log("  cluster %s | %s  NMI=%.4f ARI=%.4f sil=%.4f"
                      % (m, d, float(np.mean(nmis)), float(np.mean(aris)),
                         float(np.nanmean(sils))))

            if not args.skip_knn:
                from sklearn.model_selection import StratifiedShuffleSplit
                sss = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=TEST_SIZE,
                                             random_state=SEED)
                res = run_knn(X, labels, n_classes, list(sss.split(X, labels)))
                for k, mt, st, m5, s5 in res:
                    knn_rows.append({"model": m, "dataset": d,
                                     "group": C.model_group(m), "k": k,
                                     "Top1_mean": "%.2f" % mt, "Top1_sd": "%.2f" % st,
                                     "Top5_mean": "%.2f" % m5, "Top5_sd": "%.2f" % s5})
                top1 = [r for r in res if r[0] == 5][0][1]
                C.log("  knn     %s | %s  k=5 Top1=%.2f" % (m, d, top1))

            if groups is not None and not args.skip_knn:
                from sklearn.model_selection import GroupShuffleSplit
                # group ids are looked up by the image path relative to the
                # dataset folder, in the same order as the features
                from torchvision.datasets import ImageFolder
                ds_obj = ImageFolder(root=os.path.join(args.dataset_root, d))
                rel = [os.path.relpath(p, os.path.join(args.dataset_root, d)).replace("\\", "/")
                       for p, _ in ds_obj.samples]
                gid = np.array([groups.get((d, r), r.split("/")[0]) for r in rel])
                gss = GroupShuffleSplit(n_splits=N_SPLITS, test_size=TEST_SIZE,
                                        random_state=SEED)
                res = run_knn(X, labels, n_classes, list(gss.split(X, labels, gid)))
                for k, mt, st, m5, s5 in res:
                    grouped_rows.append({"model": m, "dataset": d,
                                         "group": C.model_group(m), "k": k,
                                         "split": "grouped",
                                         "n_groups": int(len(np.unique(gid))),
                                         "Top1_mean": "%.2f" % mt, "Top1_sd": "%.2f" % st,
                                         "Top5_mean": "%.2f" % m5, "Top5_sd": "%.2f" % s5})
            del X, Xz

    if clus_rows:
        C.write_csv(os.path.join(args.out, "R14_clustering.csv"), clus_rows)
    if knn_rows:
        C.write_csv(os.path.join(args.out, "R15_knn.csv"), knn_rows)
    if grouped_rows:
        C.write_csv(os.path.join(args.out, "R18_knn_grouped.csv"), grouped_rows)

    # group aggregates at the headline settings
    def agg(rows, key, val):
        out = {}
        for r in rows:
            out.setdefault(r[key], []).append(float(r[val]))
        return out

    if clus_rows:
        for g in C.GROUP_ORDER:
            sel = [r for r in clus_rows if r["group"] == g]
            if sel:
                gclus_rows.append({"group": g, "N_models": len({r["model"] for r in sel}),
                                   "NMI": "%.3f" % np.mean([float(x["NMI"]) for x in sel]),
                                   "ARI": "%.3f" % np.mean([float(x["ARI"]) for x in sel]),
                                   "Silhouette": "%.3f" % np.mean([float(x["Silhouette"]) for x in sel])})
        C.write_csv(os.path.join(args.out, "R16_group_clustering.csv"), gclus_rows)

    if knn_rows:
        for g in C.GROUP_ORDER:
            sel = [r for r in knn_rows if r["group"] == g and int(r["k"]) == 5]
            if sel:
                gknn_rows.append({"group": g, "N_models": len({r["model"] for r in sel}),
                                  "Top1_k5": "%.2f" % np.mean([float(x["Top1_mean"]) for x in sel])})
        C.write_csv(os.path.join(args.out, "R17_group_knn.csv"), gknn_rows)

    if groups is None:
        C.log("grouped split NOT run: no --group-manifest supplied")
    C.log("step4 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
