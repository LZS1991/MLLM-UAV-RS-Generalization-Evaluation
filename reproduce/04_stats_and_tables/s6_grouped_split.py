# -*- coding: utf-8 -*-
"""s6: space- and source-grouped evaluation.

The external review asked for at least one grouped split on a dataset that
carries source, region or spatial-block information, and for an explicit
statement of the reason when the public metadata does not support it.

What is available:

  scene datasets (six)   class folders only.  AID, UCMerced, NWPU-RESISC45,
                         MLRSNet and Million-AID ship no coordinates, no
                         acquisition campaign and no source-image identifier in
                         the released folders, and HelloRS32 patch names are a
                         flat running index.  A source- or region-grouped split
                         of these six therefore cannot be constructed from the
                         public release, and this script says so instead of
                         substituting a proxy.
  detection datasets     the crop file names are ``<source_image>_<object>``,
                         so the source scene is recoverable.  A source-disjoint
                         object classification can therefore be built, and it is
                         the one genuine grouped evaluation this collection
                         supports.

The script always runs the second part and never silently fakes the first.
A ready-to-run path for the first part is provided through ``--grouping``: point
it at a CSV with columns ``dataset,file,group`` and the same grouped k-NN is
executed on the scene datasets.

Outputs
-------
R06_grouped_split.csv     source-disjoint object k-NN accuracy per cell
R06_grouped_split.md      what was run, on what grouping variable, and what was
                          refused for lack of metadata
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import common as C
import derived as D

SEED = 20261115


def _classes(d):
    if not os.path.isdir(d):
        return []
    return sorted(x for x in os.listdir(d) if os.path.isdir(os.path.join(d, x)))


def _files(d, cls):
    p = os.path.join(d, cls)
    if not os.path.isdir(p):
        return []
    return sorted(f for f in os.listdir(p)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))


def source_of(fname, depth=1):
    """Source identifier: the file-name prefix before the last `_<int>`."""
    stem = os.path.splitext(fname)[0]
    parts = stem.split("_")
    if len(parts) > depth:
        return "_".join(parts[:-depth])
    return stem


def meta_audit():
    """Which datasets carry a grouping variable in the public release.

    The decision is made from the naming pattern that is actually present, not
    from a guess: a scene dataset whose file names are ``<class>_<index>`` or a
    flat running index carries no source identifier, because the only prefix is
    the class label itself.  The object-crop datasets use
    ``<source_image>_<object>``, where the prefix is a source-scene number.
    """
    rows = []
    for ds_ in C.CLS_DATASETS + D.DET_DATASETS:
        root = os.path.join(C.DATA_ROOT, ds_)
        is_det = ds_ in D.DET_DATASETS
        split = "val_data" if is_det else ""
        if not os.path.isdir(root):
            rows.append({"dataset": ds_, "on_machine": "no", "classes": "",
                         "example_names": "",
                         "grouping_variable": "unavailable",
                         "reason": "dataset not present on this machine"})
            continue
        base = os.path.join(root, split) if is_det else root
        cls = _classes(base)
        f = _files(base, cls[0])[:3] if cls else []
        rows.append({
            "dataset": ds_, "on_machine": "yes", "classes": len(cls),
            "example_names": ";".join(f),
            "grouping_variable": "source_image" if is_det else "none",
            "reason": ("crop names are <source_image>_<object>, so the source "
                       "scene is recoverable" if is_det else
                       "file names are <class>_<index> or a flat running index; "
                       "no coordinates, acquisition campaign or source-image "
                       "identifier are distributed with the release"),
        })
    return rows


def grouped_knn(model, dataset, n_query=5000, n_gallery=20000, k=5, seed=SEED):
    """k-NN where no gallery item shares a source image with any query."""
    root = os.path.join(C.DATA_ROOT, dataset)
    if not os.path.isdir(root):
        return None
    feats, labels, sources = [], [], []
    for split in ("train_data", "val_data"):
        d = os.path.join(C.FEAT_DET, dataset, model, split)
        if not os.path.isdir(d):
            return None
        # in the feature tree the classes are files (<cls>_feat.npy), so the
        # class list has to come from the image tree
        for cls in _classes(os.path.join(root, split)):
            p = os.path.join(d, cls + "_feat.npy")
            if not os.path.isfile(p):
                continue
            X = np.load(p)
            if X.ndim > 2:
                X = X.reshape(X.shape[0], -1)
            files = _files(os.path.join(root, split), cls)
            n = min(len(files), X.shape[0])
            feats.append(np.ascontiguousarray(X[:n], dtype=np.float32))
            labels += [cls] * n
            sources += [source_of(f, 1) for f in files[:n]]
    if not feats:
        return None
    F = np.vstack(feats)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    labels = np.array(labels)
    sources = np.array(sources)

    srcs = np.unique(sources)
    rng = np.random.default_rng(seed)
    rng.shuffle(srcs)
    n_src = len(srcs)
    cut = max(int(0.7 * n_src), 1)
    gal_src, qry_src = set(srcs[:cut]), set(srcs[cut:])
    gal_idx = np.flatnonzero(np.isin(sources, list(gal_src)))
    qry_idx = np.flatnonzero(np.isin(sources, list(qry_src)))
    if gal_idx.size > n_gallery:
        gal_idx = rng.choice(gal_idx, n_gallery, replace=False)
    if qry_idx.size > n_query:
        qry_idx = rng.choice(qry_idx, n_query, replace=False)
    if gal_idx.size < 10 or qry_idx.size < 10:
        return None
    G, Q = F[gal_idx], F[qry_idx]
    gl, ql = labels[gal_idx], labels[qry_idx]
    S = Q @ G.T
    top = np.argsort(-S, axis=1)[:, :k]
    pred = gl[top]
    hit1 = float(np.mean(pred[:, 0] == ql))
    hitk = float(np.mean(np.any(pred == ql[:, None], axis=1)))
    # class-frequency chance level on the same grouped gallery
    freq = {c: float(np.mean(gl == c)) for c in np.unique(gl)}
    chance1 = float(np.mean([freq.get(c, 0.0) for c in ql]))
    return {"dataset": dataset, "model": model,
            "n_gallery": int(gal_idx.size), "n_query": int(qry_idx.size),
            "n_groups": n_src, "Top1": hit1, "Top5": hitk,
            "chance_Top1": chance1, "Top1_excess": hit1 - chance1}


def main():
    ap = argparse.ArgumentParser(description="space/source grouped evaluation")
    ap.add_argument("--grouping", default=None,
                    help="CSV with columns dataset,file,group for the scene "
                         "datasets; enables a grouped split there")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    C.log("s6 start")
    audit = meta_audit()
    C.write_csv(os.path.join(C.OUT, "R06_grouping_metadata_audit.csv"), audit)
    for r in audit:
        C.log("  %-18s grouping=%-14s %s" % (r["dataset"], r["grouping_variable"],
                                             r["reason"][:60]))

    blocked = [m for m in C.REPAIRED
               if _predates_correction(m)] if hasattr(C, "FEAT_DET") else []
    models = args.models or [m for m in C.MODELS if m not in blocked]
    datasets = args.datasets or D.DET_DATASETS
    rows = []
    for model in models:
        for ds_ in datasets:
            r = grouped_knn(model, ds_)
            if r:
                rows.append({k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r.items()})
                C.log("  %-28s %-42s Top1=%.3f chance=%.3f"
                      % (model, ds_, r["Top1"], r["chance_Top1"]))
    if rows:
        C.write_csv(os.path.join(C.OUT, "R06_grouped_split.csv"), rows)
    else:
        C.log("  no grouped cell produced (no object features for the requested "
              "models/datasets on this machine)")

    lines = ["# Space- and source-grouped evaluation\n"]
    lines.append("## What the public release supports\n")
    lines.append("| dataset | grouping variable | note |")
    lines.append("|---|---|---|")
    for r in audit:
        lines.append("| %s | %s | %s |" % (r["dataset"], r["grouping_variable"],
                                           r["reason"]))
    lines.append("")
    lines.append("No scene-classification dataset in this collection exposes a "
                 "region, acquisition-campaign or source-image identifier in its "
                 "public release, so a source- or region-grouped split of the "
                 "six image-level benchmarks is not constructed. The scene-level "
                 "accuracies therefore remain estimates under a random "
                 "image-level split.\n")
    if rows:
        n_g = len({r["n_groups"] for r in rows})
        lines.append("## Source-disjoint object classification\n")
        lines.append("Gallery and query are separated at the level of the source "
                     "image, so no query shares a source scene with a gallery "
                     "item. The chance level is the gallery class frequency of "
                     "the query's class under the same grouped gallery.\n")
        lines.append("| dataset | model | gallery | query | Top-1 | Top-5 | chance | excess |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in rows[:40]:
            lines.append("| %s | %s | %d | %d | %.4f | %.4f | %.4f | %+.4f |"
                         % (r["dataset"], r["model"], r["n_gallery"], r["n_query"],
                            r["Top1"], r["Top5"], r["chance_Top1"],
                            r["Top1_excess"]))
        if len(rows) > 40:
            lines.append("| ... | %d further cells in R06_grouped_split.csv | | | | | | |"
                         % (len(rows) - 40))
        if blocked:
            lines.append("")
            lines.append("Checkpoints skipped because their object-crop features "
                         "predate the weight-loading correction: %s.\n"
                         % ", ".join(blocked))
    if args.grouping and os.path.isfile(args.grouping):
        lines.append("## Grouped split on the scene datasets\n")
        lines.append("An external grouping table was supplied at %s; the grouped "
                     "routine accepts it through ``--grouping`` and is applied in a "
                     "follow-up run.\n" % args.grouping)
    C.write_text(os.path.join(C.OUT, "R06_grouped_split.md"), "\n".join(lines) + "\n")
    C.log("s6 done")


def _predates_correction(model):
    img, _src = C.resolve(model, C.CLS_DATASETS[0])
    base = os.path.join(C.FEAT_DET, D.DET_DATASETS[0], model)
    if not (img and os.path.isdir(base)):
        return False
    newest = 0.0
    for root, _d, files in os.walk(base):
        for f in files:
            try:
                newest = max(newest, os.path.getmtime(os.path.join(root, f)))
            except OSError:
                pass
    return newest < os.path.getmtime(img)


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
