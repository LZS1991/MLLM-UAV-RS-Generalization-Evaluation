# -*- coding: utf-8 -*-
"""Derived-product layer for 04_stats_and_tables.

Every statistic that can be formed from per-cell numbers is built here from the
frozen products of ``03_pipeline_rebuild_out/``, so that the statistical scripts
run on any machine that has that folder, with or without the 21 GB feature
cache.  Nothing in this module reads a feature matrix.

The three inputs used are

  R01_pca_per_model_dataset.csv   192 rows: r1, R3, H_var, R_mean, d_feat, n
  R02_frechet_per_pair.csv        32 x 15 rows: mean_term, cov_term, d2_frechet
  R03_frechet_summary.csv         32 rows: per-model mean and sd of d2

and, when present, the manuscript-side L3 tables

  S13.1_clustering_metrics.csv    NMI / ARI / silhouette per model x dataset
  S13.2_kNN_metrics_summary.csv   Top-1 / Top-5 per k
  S13.3_fisher_metrics.csv        object-level distance ratio per split
  S13.4_retrieval_evaluation.csv  Recall@k / mAP per model x detection dataset
"""
from __future__ import annotations

import csv
import os

import numpy as np

import common as C

DERIVED = C.PREV
PAPER_TABLES = C.PAPER_TABLES

#: ``tables/<name>`` in the manuscript folder is one possible location; on a
#: machine where the tables live under the data root it is another.  Every read
#: goes through C.table_path / C.prev_path so the drive letter does not matter.
def tpath(name):
    return C.table_path(name)


def dpath(name):
    return C.prev_path(name)

DET_DATASETS = [
    "DOTA-v2.0_cropped_objects_224",
    "NWPU_VHR-10_cropped_objects_224",
    "RSOD_cropped_objects_224",
    "TGRS-HRRSD_cropped_objects_224",
    "UAVDT_COCO_cropped_objects_224",
    "VisDrone2019-DET-COCO_cropped_objects_224",
]

#: short names used by the manuscript tables
DET_LABEL = {
    "DOTA-v2.0_cropped_objects_224": "DOTA-v2.0",
    "NWPU_VHR-10_cropped_objects_224": "NWPU-VHR-10",
    "RSOD_cropped_objects_224": "RSOD",
    "TGRS-HRRSD_cropped_objects_224": "TGRS-HRRSD",
    "UAVDT_COCO_cropped_objects_224": "UAVDT",
    "VisDrone2019-DET-COCO_cropped_objects_224": "VisDrone2019-DET",
}

GEOM_METRICS = ["r1_mean", "R3_mean", "H_var_mean", "frechet_sq_mean"]
GEOM_LABEL = {"r1_mean": "R1", "R3_mean": "R3", "H_var_mean": "H_var",
              "frechet_sq_mean": "d2_Frechet"}


# --------------------------------------------------------------------------
# readers
# --------------------------------------------------------------------------
def read_csv(path, encoding="utf-8-sig"):
    with open(path, encoding=encoding, newline="") as f:
        return list(csv.DictReader(f))


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def per_cell():
    """192 rows: model, dataset, group, r1, R3, H_var, R_mean, d_feat, n."""
    path = dpath("R01_pca_per_model_dataset.csv")
    rows = read_csv(path)
    out = []
    for r in rows:
        out.append({
            "model": r["model"], "dataset": r["dataset"], "group": r["group"],
            "r1": _f(r["r1"]), "R3": _f(r["R3"]), "H_var": _f(r["H_var"]),
            "R_mean": _f(r["R_mean"]), "d_feat": int(float(r["d_feat"])),
            "n": int(float(r["n"])),
        })
    return out


def frechet_pairs():
    path = dpath("R02_frechet_per_pair.csv")
    return [{"model": r["model"], "pair": r["pair"],
             "mean_term": _f(r["mean_term"]), "cov_term": _f(r["cov_term"]),
             "d2": _f(r["d2_frechet"])} for r in read_csv(path)]


def frechet_summary():
    path = dpath("R03_frechet_summary.csv")
    return [{"model": r["model"], "group": r["group"],
             "d2_mean": _f(r["d2_frechet_mean"]),
             "d2_sd": _f(r["d2_frechet_sd"])} for r in read_csv(path)]


def per_model_geometry():
    """32 rows: per-model cross-dataset means of the four geometry metrics."""
    cells = per_cell()
    pairs = frechet_summary()
    d2 = {r["model"]: r for r in pairs}
    acc = {}
    for c in cells:
        a = acc.setdefault(c["model"], {"_v": {k: [] for k in
                                               ("r1", "R3", "H_var", "R_mean")}})
        for k in a["_v"]:
            a["_v"][k].append(c[k])
        a["group"] = c["group"]
        a["d_feat"] = c["d_feat"]
    rows = []
    for m in C.MODELS:
        a = acc[m]
        v = a["_v"]
        rows.append({
            "model": m, "group": C.model_group(m), "family": C.family_of(m),
            "d_feat": a["d_feat"],
            "r1_mean": float(np.mean(v["r1"])),
            "R3_mean": float(np.mean(v["R3"])),
            "H_var_mean": float(np.mean(v["H_var"])),
            "R_mean_mean": float(np.mean(v["R_mean"])),
            "frechet_sq_mean": d2[m]["d2_mean"],
            "frechet_sq_sd": d2[m]["d2_sd"],
        })
    return rows


# --------------------------------------------------------------------------
# manuscript-side L3 tables
# --------------------------------------------------------------------------
def clustering():
    """model, dataset, NMI, ARI, silhouette from S13.1."""
    path = tpath("S13.1_clustering_metrics.csv")
    out = []
    for r in read_csv(path):
        out.append({
            "model": r["Model"], "dataset": r["Dataset"],
            "NMI": _f(r["NMI(mean±std)"].split("±")[0]),
            "ARI": _f(r["ARI(mean±std)"].split("±")[0]),
            "silhouette": _f(r["Silhouette(mean±std)"].split("±")[0]),
        })
    return out


def knn(k=5):
    path = tpath("S13.2_kNN_metrics_summary.csv")
    out = []
    for r in read_csv(path):
        if int(float(r["k"])) != k:
            continue
        out.append({"model": r["Model"], "dataset": r["Dataset"],
                    "k": k, "top1": _f(r["Top1_mean"]),
                    "top5": _f(r["Top5_mean"])})
    return out


def distance_ratio(split="val_data"):
    path = tpath("S13.3_fisher_metrics.csv")
    out = []
    for r in read_csv(path):
        if r["split"] != split:
            continue
        out.append({"model": r["model_name"], "dataset": r["dataset"],
                    "J": _f(r["fisher_ratio_b_over_a"])})
    return out


def retrieval():
    path = tpath("S13.4_retrieval_evaluation.csv")
    out = []
    for r in read_csv(path):
        out.append({"model": r["Model"], "dataset": r["Dataset"],
                    "R1": _f(r["Recall@1"]), "R5": _f(r["Recall@5"]),
                    "R10": _f(r["Recall@10"]), "mAP": _f(r["mAP"])})
    return out


def group_means(rows, key, by="group"):
    acc = {}
    for r in rows:
        if r.get(key) is None or not np.isfinite(r[key]):
            continue
        acc.setdefault(r[by], []).append(r[key])
    return {g: float(np.mean(v)) for g, v in acc.items()}


# --------------------------------------------------------------------------
# availability
# --------------------------------------------------------------------------
def availability():
    """Which derived inputs exist on this machine, and where they were found."""
    items = {
        "R01_pca_per_model_dataset": "R01_pca_per_model_dataset.csv",
        "R02_frechet_per_pair": "R02_frechet_per_pair.csv",
        "R03_frechet_summary": "R03_frechet_summary.csv",
    }
    out = {}
    for k, f in items.items():
        out[k] = os.path.isfile(dpath(f))
    for f in ("S13.1_clustering_metrics.csv", "S13.2_kNN_metrics_summary.csv",
              "S13.3_fisher_metrics.csv", "S13.4_retrieval_evaluation.csv"):
        out["paper/" + f] = os.path.isfile(tpath(f))
    return out


def describe(name):
    """Where a given logical input was looked for."""
    f = name.split("/", 1)[-1]
    if name.startswith("paper/"):
        return C.table_path(f)
    return C.prev_path(f)


def require(names):
    """Stop the step, without a traceback, when an input is absent."""
    avail = availability()
    missing = [n for n in names if not avail.get(n, False)]
    if missing:
        msg = ["missing derived inputs: " + ", ".join(missing)]
        for n in missing:
            msg.append("  wanted %s" % describe(n))
        msg.append(C.search_report())
        msg.append("set R15_PREV / R15_TABLES (or R15_DATA_ROOT) to the right "
                   "folders and rerun")
        raise C.SkipStep("\n".join(msg))


# --------------------------------------------------------------------------
# statistics that operate on per-model rows
# --------------------------------------------------------------------------
def _rankdata(a):
    return C.rankdata(a)


def bootstrap_spearman(x, y, clusters, n_boot=5000, seed=0, min_n=6):
    """Cluster bootstrap over ``clusters`` (model families)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    clusters = np.asarray(clusters)
    uniq = list(dict.fromkeys(clusters.tolist()))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(uniq), len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(clusters == uniq[k]) for k in pick])
        if idx.size < min_n:
            continue
        if np.unique(x[idx]).size < 3 or np.unique(y[idx]).size < 3:
            continue
        r = C.spearman(x[idx], y[idx])
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 50:
        return float("nan"), float("nan"), len(vals)
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), len(vals))


def perm_spearman(x, y, n_perm=10000, seed=0):
    return C.perm_p_spearman(x, y, n_perm=n_perm, seed=seed)


def within_dataset_spearman(rows, key_x, key_y, dataset_key="dataset"):
    """Spearman computed separately inside each dataset; returns the range."""
    out = {}
    dsets = list(dict.fromkeys(r[dataset_key] for r in rows))
    for d in dsets:
        sub = [r for r in rows if r[dataset_key] == d]
        x = [r[key_x] for r in sub]
        y = [r[key_y] for r in sub]
        if len(sub) < 8:
            continue
        rho, p = C.perm_p_spearman(x, y, n_perm=2000, seed=0)
        out[d] = {"rho": rho, "p": p, "n": len(sub)}
    return out


def selfcheck():
    print(C.search_report())
    print("-" * 60)
    for k, v in availability().items():
        print("  %-45s %s" % (k, "OK" if v else "MISS"))
    if availability()["R01_pca_per_model_dataset"]:
        pm = per_model_geometry()
        g = [r for r in pm if r["model"] == "GFM_SwinB"][0]
        print("  GFM_SwinB R3=%.4f d2=%.4f d_feat=%d"
              % (g["R3_mean"], g["frechet_sq_mean"], g["d_feat"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(selfcheck())
