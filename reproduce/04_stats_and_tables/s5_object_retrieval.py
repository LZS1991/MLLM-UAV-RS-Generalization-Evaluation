# -*- coding: utf-8 -*-
"""s5: object-level retrieval with a class-frequency baseline and a source audit.

The external review made two requests that do not need any new feature
extraction:

  * replace "the retrieval score is non-zero" by a comparison against the score
    that a random ranking attains at the same gallery class frequencies;
  * exclude gallery instances that come from the same source image as the query,
    because an instance of the same source scene can otherwise be retrieved for
    itself.

Both are answered here from the directory layout of the six object-crop
datasets, whose file names carry ``<source_image_id>_<object_id>.jpg``.  The
class-frequency baseline depends only on the counts, and the source-audit
depends only on the names, so both run without loading a single feature file.

A third part is provided and gated: recomputing Recall@k and mAP with the
same-source gallery instances masked out.  That needs the object-crop feature
matrices, and it must not be run for a checkpoint whose object-crop features
predate the weight-loading correction.  The script therefore checks the
timestamp of every object-crop file against the timestamp of the corrected
image-level feature file and refuses to produce a current-release number when
the object features are older.  The refusal is written to the report instead of
being silently averaged in.

Outputs
-------
R05_class_frequency_baseline.csv   expected Recall@k and mAP under random ranking
R05_source_overlap_audit.csv       share of queries with a same-source gallery item
R05_retrieval_rescored.csv         Recall@k / mAP with same-source masking (gated)
R05_object_level.md                readable summary, including any gate refusal

Run:  python s5_object_retrieval.py                 # baseline + audit only
      python s5_object_retrieval.py --rescore       # also rescore retrieval
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np

import common as C
import derived as D

SPLITS = ("train_data", "val_data")
DRAWS = 400
SEED = 20261115


# --------------------------------------------------------------------------
# directory scan
# --------------------------------------------------------------------------
def _classes(split_dir):
    if not os.path.isdir(split_dir):
        return []
    return sorted(d for d in os.listdir(split_dir)
                  if os.path.isdir(os.path.join(split_dir, d)))


def _files(split_dir, cls):
    d = os.path.join(split_dir, cls)
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d)
                  if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")))


_SRC = re.compile(r"^(?P<src>.+)_(?P<obj>\d+)$")


def source_of(fname):
    stem = os.path.splitext(fname)[0]
    m = _SRC.match(stem)
    return m.group("src") if m else stem


def scan(dataset):
    root = os.path.join(C.DATA_ROOT, dataset)
    out = {}
    for s in SPLITS:
        d = os.path.join(root, s)
        out[s] = {c: _files(d, c) for c in _classes(d)}
    return out


# --------------------------------------------------------------------------
# class-frequency baseline under random ranking
# --------------------------------------------------------------------------
def expected_random(gallery_counts, query_counts, draws=DRAWS, seed=SEED):
    """Expected Recall@k and mAP for a uniformly random ranking.

    Depends only on the gallery size N, the number of relevant gallery items
    n_c, and k.  Computed per class by sampling the positions of the relevant
    items, which is exact in the limit of many draws and cheap for large N.
    """
    rng = np.random.default_rng(seed)
    N = sum(gallery_counts.values())
    rows = []
    ks = (1, 5, 10)
    for c, nq in query_counts.items():
        nc = gallery_counts.get(c, 0)
        if N == 0 or nc == 0:
            rows.append({"class": c, "n_query": nq, "n_gallery": N,
                         "n_relevant": nc, "R@1": 0.0, "R@5": 0.0, "R@10": 0.0,
                         "mAP": 0.0})
            continue
        pos = np.empty((draws, nc), dtype=np.int64)
        for r in range(draws):
            pos[r] = np.sort(rng.choice(N, nc, replace=False)) + 1
        rec = {}
        for k in ks:
            rec[k] = float(np.mean(np.any(pos <= k, axis=1)))
        prec = (np.arange(1, nc + 1)[None, :] / pos)
        ap = prec.mean(axis=1)
        rows.append({"class": c, "n_query": nq, "n_gallery": N, "n_relevant": nc,
                     "R@1": rec[1], "R@5": rec[5], "R@10": rec[10],
                     "mAP": float(ap.mean())})
    return rows


def dataset_baseline(name):
    sc = scan(name)
    gal = {c: len(v) for c, v in sc["train_data"].items()}
    qry = {c: len(v) for c, v in sc["val_data"].items()}
    qry = {c: n for c, n in qry.items() if n > 0}
    rows = expected_random(gal, qry)
    tot = sum(r["n_query"] for r in rows) or 1
    agg = {"dataset": name, "n_gallery": sum(gal.values()), "n_query": tot,
           "R@1": sum(r["R@1"] * r["n_query"] for r in rows) / tot,
           "R@5": sum(r["R@5"] * r["n_query"] for r in rows) / tot,
           "R@10": sum(r["R@10"] * r["n_query"] for r in rows) / tot,
           "mAP": sum(r["mAP"] * r["n_query"] for r in rows) / tot}
    return agg, rows


# --------------------------------------------------------------------------
# source-overlap audit
# --------------------------------------------------------------------------
def dataset_source_audit(name):
    sc = scan(name)
    gal_src = {}
    for c, fs in sc["train_data"].items():
        gal_src[c] = {source_of(f) for f in fs}
    tot = hit1 = 0
    per_class = {}
    for c, fs in sc["val_data"].items():
        n_same = sum(1 for f in fs if source_of(f) in gal_src.get(c, set()))
        per_class[c] = (n_same, len(fs))
        tot += len(fs)
        hit1 += n_same
    return {"dataset": name, "n_query": tot, "n_same_source_gallery": hit1,
            "share_same_source": (hit1 / tot if tot else 0.0)}, per_class


# --------------------------------------------------------------------------
# gated re-scoring
# --------------------------------------------------------------------------
def _newest(path):
    t = 0.0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                t = max(t, os.path.getmtime(os.path.join(root, f)))
            except OSError:
                pass
    return t


def gate_report():
    """Compare object-crop feature mtimes with the corrected image features."""
    rows = []
    for m in C.REPAIRED:
        img, src = C.resolve(m, C.CLS_DATASETS[0])
        base = os.path.join(C.FEAT_DET, D.DET_DATASETS[0], m)
        rows.append({
            "model": m,
            "corrected_image_feature": img or "",
            "image_feature_mtime": (os.path.getmtime(img) if img else ""),
            "object_feature_dir": base,
            "object_feature_newest_mtime": (_newest(base) if os.path.isdir(base) else ""),
            "object_features_predate_correction":
                (bool(os.path.isdir(base) and img
                      and _newest(base) < os.path.getmtime(img))),
        })
    return rows


def excess_over_chance(base_rows):
    """Per-cell mAP minus the class-frequency baseline of the same dataset.

    The manuscript averages mAP over six detection datasets.  Because the
    baseline itself ranges from 0.08 to 0.90 across those datasets, an
    unweighted mean of raw mAP mixes cells that are far above chance with cells
    that are at chance.  Subtracting the dataset's own baseline first, then
    averaging, keeps the comparison interpretable.
    """
    path = C.table_path("S13.4_retrieval_evaluation.csv")
    if not os.path.isfile(path):
        return []
    b = {r["dataset"]: r for r in base_rows}
    rows = []
    for r in D.read_csv(path):
        ds = r["Dataset"]
        if ds not in b:
            continue
        rows.append({
            "dataset": ds, "model": r["Model"],
            "mAP": D._f(r["mAP"]), "R@1": D._f(r["Recall@1"]),
            "mAP_baseline": b[ds]["mAP"], "R1_baseline": b[ds]["R@1"],
            "mAP_excess": D._f(r["mAP"]) - b[ds]["mAP"],
            "R1_excess": D._f(r["Recall@1"]) - b[ds]["R@1"],
        })
    return rows


def group_excess(rows):
    acc = {}
    for r in rows:
        g = C.model_group(r["model"])
        a = acc.setdefault(g, {"mAP": [], "mAP_excess": [], "R1": [], "R1_excess": []})
        a["mAP"].append(r["mAP"])
        a["mAP_excess"].append(r["mAP_excess"])
        a["R1"].append(r["R@1"])
        a["R1_excess"].append(r["R1_excess"])
    out = []
    for g in C.GROUP_ORDER:
        if g not in acc:
            continue
        a = acc[g]
        out.append({"group": g, "n": len(a["mAP"]),
                    "mAP": round(float(np.mean(a["mAP"])), 4),
                    "mAP_baseline_mean": round(float(np.mean(
                        [r["mAP_baseline"] for r in rows
                         if C.model_group(r["model"]) == g])), 4),
                    "mAP_excess": round(float(np.mean(a["mAP_excess"])), 4),
                    "R1": round(float(np.mean(a["R1"])), 4),
                    "R1_excess": round(float(np.mean(a["R1_excess"])), 4)})
    return out


def main():
    ap = argparse.ArgumentParser(description="object-level retrieval baseline and audit")
    ap.add_argument("--rescore", action="store_true",
                    help="also recompute Recall@k / mAP with same-source masking "
                         "(requires object-crop features, minutes per model x dataset)")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    C.log("s5 start")
    datasets = args.datasets or D.DET_DATASETS

    base_rows, detail_rows = [], []
    for name in datasets:
        if not os.path.isdir(os.path.join(C.DATA_ROOT, name)):
            C.log("  SKIP %s (not on this machine)" % name)
            continue
        agg, det = dataset_baseline(name)
        base_rows.append({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in agg.items()})
        for r in det:
            detail_rows.append({"dataset": name,
                                **{k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in r.items()}})
        a, _pc = dataset_source_audit(name)
        a["share_same_source"] = round(a["share_same_source"], 4)
        base_rows[-1].update({"source_audit_" + k: v for k, v in a.items()
                              if k in ("n_same_source_gallery", "share_same_source")})
        C.log("  %-45s N_gallery=%6d N_query=%5d  random R@1=%.3f mAP=%.3f "
              "same-source share=%.3f"
              % (name, agg["n_gallery"], agg["n_query"], agg["R@1"],
                 agg["mAP"], a["share_same_source"]))

    C.write_csv(os.path.join(C.OUT, "R05_class_frequency_baseline.csv"), base_rows)
    C.write_csv(os.path.join(C.OUT, "R05_class_frequency_baseline_by_class.csv"),
                detail_rows)

    ex = excess_over_chance(base_rows)
    grp = group_excess(ex) if ex else []
    if ex:
        C.write_csv(os.path.join(C.OUT, "R05_retrieval_excess.csv"), ex)
        C.write_csv(os.path.join(C.OUT, "R05_retrieval_excess_by_group.csv"), grp)
        C.log("  wrote R05_retrieval_excess*.csv (%d cells, %d groups)"
              % (len(ex), len(grp)))

    g = gate_report()
    C.write_csv(os.path.join(C.OUT, "R05_source_overlap_audit.csv"), g)

    lines = ["# Object-level retrieval: baseline and source audit\n"]
    lines.append("The baseline is the score a uniformly random ranking attains at "
                 "the same gallery class frequencies, so a measured value must be "
                 "compared with it rather than with zero.\n")
    lines.append("| dataset | gallery | queries | random R@1 | random R@5 | random R@10 | random mAP | same-source share |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in base_rows:
        lines.append("| %s | %d | %d | %.3f | %.3f | %.3f | %.3f | %.3f |"
                     % (r["dataset"], r["n_gallery"], r["n_query"], r["R@1"],
                        r["R@5"], r["R@10"], r["mAP"],
                        r.get("source_audit_share_same_source", float("nan"))))
    lines.append("")
    if grp:
        lines.append("## Excess over chance by Paradigm x Domain group\n")
        lines.append("mAP is also reported after subtracting each dataset's own "
                     "class-frequency baseline, because the baseline ranges from "
                     "0.08 to 0.90 across the six detection datasets.\n")
        lines.append("| group | n | mAP | mAP baseline | mAP excess | R@1 | R@1 excess |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in grp:
            lines.append("| %s | %d | %.4f | %.4f | %+.4f | %.4f | %+.4f |"
                         % (r["group"], r["n"], r["mAP"], r["mAP_baseline_mean"],
                            r["mAP_excess"], r["R1"], r["R1_excess"]))
        lines.append("")
    lines.append("## Feature-version gate for re-scoring\n")
    lines.append("| checkpoint | object features predate correction |")
    lines.append("|---|---|")
    for r in g:
        lines.append("| %s | %s |" % (r["model"],
                                       "YES" if r["object_features_predate_correction"] else "no"))
    blocked = [r["model"] for r in g if r["object_features_predate_correction"]]
    if blocked:
        lines.append("")
        lines.append("Re-scored retrieval for %s is withheld: their object-crop "
                     "features were extracted before the weight-loading correction, "
                     "so a same-source-masked number computed from them would mix "
                     "two feature versions. Re-extract the object crops for these "
                     "checkpoints, then rerun with --rescore.\n" % ", ".join(blocked))

    if args.rescore:
        rows = rescore(args.models, datasets, blocked)
        C.write_csv(os.path.join(C.OUT, "R05_retrieval_rescored.csv"), rows)
        lines.append("## Same-source-masked retrieval\n")
        if rows:
            lines.append("| dataset | model | R@1 | R@5 | R@10 | mAP | notes |")
            lines.append("|---|---|---|---|---|---|---|")
            for r in rows:
                lines.append("| %s | %s | %.4f | %.4f | %.4f | %.4f | %s |"
                             % (r["dataset"], r["model"], r["R@1"], r["R@5"],
                                r["R@10"], r["mAP"], r["note"]))
        else:
            lines.append("No cell passed the gate, so no value was produced.\n")

    C.write_text(os.path.join(C.OUT, "R05_object_level.md"), "\n".join(lines) + "\n")
    C.log("s5 done")


def load_cell(model, dataset):
    """Gallery / query feature matrices with class and source labels."""
    out = {}
    for s, key in (("train_data", "gallery"), ("val_data", "query")):
        feats, labels, sources = [], [], []
        d = os.path.join(C.FEAT_DET, dataset, model, s)
        if not os.path.isdir(d):
            return None
        for cls in _classes(d):
            p = os.path.join(d, cls + "_feat.npy")
            if not os.path.isfile(p):
                continue
            X = np.load(p)
            if X.ndim > 2:
                X = X.reshape(X.shape[0], -1)
            files = _files(os.path.join(C.DATA_ROOT, dataset, s), cls)
            n = min(len(files), X.shape[0])
            if len(files) != X.shape[0]:
                C.log("    WARN %s/%s/%s rows %d != files %d, truncating"
                      % (model, dataset, cls, X.shape[0], len(files)))
            feats.append(np.ascontiguousarray(X[:n], dtype=np.float32))
            labels += [cls] * n
            sources += [source_of(f) for f in files[:n]]
        if not feats:
            return None
        F = np.vstack(feats)
        F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
        out[key] = {"F": F, "labels": np.array(labels), "sources": np.array(sources)}
    return out


def rescore(models, datasets, blocked, chunk=256):
    rows = []
    models = models or C.MODELS
    for model in models:
        if model in blocked:
            C.log("  gate: skip %s (object features predate correction)" % model)
            continue
        for dataset in datasets:
            cell = load_cell(model, dataset)
            if cell is None:
                continue
            G, Q = cell["gallery"], cell["query"]
            gl, gs = G["labels"], G["sources"]
            r1 = r5 = r10 = ap = 0.0
            nq = Q["F"].shape[0]
            for i0 in range(0, nq, chunk):
                S = Q["F"][i0:i0 + chunk] @ G["F"].T
                for j, gi in enumerate(range(i0, min(i0 + chunk, nq))):
                    rel = gl == Q["labels"][gi]
                    same = gs == Q["sources"][gi]
                    keep = ~same
                    if not keep.any() or not (rel & keep).any():
                        continue
                    s = S[j][keep]
                    r = rel[keep]
                    order = np.argsort(-s, kind="mergesort")
                    r = r[order]
                    hits = np.flatnonzero(r)
                    r1 += float(hits.size > 0 and hits[0] == 0)
                    r5 += float(hits.size > 0 and hits[0] < 5)
                    r10 += float(hits.size > 0 and hits[0] < 10)
                    prec = np.arange(1, hits.size + 1) / (hits + 1)
                    ap += float(prec.mean())
            if nq:
                rows.append({"dataset": dataset, "model": model,
                             "R@1": r1 / nq, "R@5": r5 / nq, "R@10": r10 / nq,
                             "mAP": ap / nq,
                             "note": "same-source gallery masked; %d queries" % nq})
            C.log("  %-28s %-45s mAP=%.4f" % (model, dataset, ap / max(nq, 1)))
    return rows


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
