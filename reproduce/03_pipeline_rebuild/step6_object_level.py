# -*- coding: utf-8 -*-
"""Step 6 -- object-level separability and retrieval, plus the class-matched
random baseline requested in review.

Part A re-runs the two archived object-level scripts on the unified feature
directory, because both take their paths from Config and neither exposes a CLI:

    07_Step3_01_object_feature_separability_calculation.py  -> distance ratio
    07_Step4_02_image_retrieval_evaluation.py               -> Recall@k / mAP

Part B computes the random-ranking reference that the paper previously omitted.
The reference needs no features at all: it depends only on the gallery and query
class composition, which is read from the cropped-object folder tree
(<det-root>/<dataset>/<class>/<split>/... or <det-root>/<dataset>/<split>/<class>/...).
For a query of class c with g same-class items in a gallery of size G, the
expected Recall@k under random ordering is 1 - C(G-g, k)/C(G, k), and the
expected average precision is obtained by Monte Carlo over random permutations
(--draws, fixed seed).

Outputs
  R21_object_distance_ratio.csv      collected from the official script
  R22_retrieval.csv                  collected from the official script
  R23_retrieval_random_baseline.csv  class-matched random reference per dataset
  R23b_retrieval_vs_chance.csv       observed minus chance, per model and dataset
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

DET_SCRIPTS = [
    ("07_Step3_01_object_feature_separability_calculation.py", "R21_object_distance_ratio.csv"),
    ("07_Step4_02_image_retrieval_evaluation.py", "R22_retrieval.csv"),
]


def detect_layout(det_root, dataset):
    """Return (layout, classes, split_names) for one cropped-object dataset."""
    root = os.path.join(det_root, dataset)
    if not os.path.isdir(root):
        return None, [], []
    entries = [e for e in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, e))]
    if not entries:
        return None, [], []
    # layout A: <dataset>/<split>/<class>/...
    sub = [e for e in sorted(os.listdir(os.path.join(root, entries[0])))
           if os.path.isdir(os.path.join(root, entries[0], e))]
    if entries[0].lower().startswith(("train", "val", "test")) and sub:
        return "split_first", sub, entries
    # layout B: <dataset>/<class>/<split>/...
    sub2 = [e for e in sorted(os.listdir(os.path.join(root, entries[0])))
            if os.path.isdir(os.path.join(root, entries[0], e))]
    if sub2 and any(s.lower().startswith(("train", "val", "test")) for s in sub2):
        return "class_first", entries, sub2
    return "flat", entries, []


def count_instances(det_root, dataset):
    """Return {'gallery': {class: n}, 'query': {class: n}} for one dataset."""
    root = os.path.join(det_root, dataset)
    layout, classes, splits = detect_layout(det_root, dataset)
    gal, qry = {}, {}
    if layout == "split_first":
        for s in splits:
            low = s.lower()
            tgt = gal if low.startswith("train") else qry
            for c in classes:
                cdir = os.path.join(root, s, c)
                if not os.path.isdir(cdir):
                    continue
                n = sum(len([f for f in fs if os.path.isfile(os.path.join(cdir, f))])
                        for _, _, fs in os.walk(cdir))
                tgt[c] = tgt.get(c, 0) + n
    elif layout == "class_first":
        for c in classes:
            for s in splits:
                low = s.lower()
                tgt = gal if low.startswith("train") else qry
                cdir = os.path.join(root, c, s)
                if not os.path.isdir(cdir):
                    continue
                n = sum(len([f for f in fs if os.path.isfile(os.path.join(cdir, f))])
                        for _, _, fs in os.walk(cdir))
                tgt[c] = tgt.get(c, 0) + n
    return {"gallery": gal, "query": qry, "layout": layout}


def expected_recall(g, G, k):
    """P(at least one of the g relevant items falls in the top k) under random order."""
    if G <= 0 or g <= 0:
        return 0.0
    k = min(k, G)
    # 1 - C(G-g, k) / C(G, k)
    num = 1.0
    for i in range(k):
        num *= max(G - g - i, 0) / max(G - i, 1)
    return 1.0 - num


def expected_ap(g, G, draws, rng):
    """Monte Carlo expected average precision for random ranking."""
    if G <= 0 or g <= 0:
        return 0.0
    if g >= G:
        return 1.0
    aps = np.empty(draws)
    for t in range(draws):
        relevant = np.zeros(G, dtype=bool)
        relevant[rng.choice(G, g, replace=False)] = True
        order = rng.permutation(G)
        rel_sorted = relevant[order]
        hits = np.flatnonzero(rel_sorted)
        prec = (np.arange(1, g + 1) / (hits + 1.0))
        aps[t] = prec.mean()
    return float(aps.mean())


def main():
    ap = C.base_parser("Step 6: object-level metrics + random baseline")
    ap.add_argument("--unified-dir", default=None)
    ap.add_argument("--det-root", default=None,
                    help="root holding the *_cropped_objects_224 dataset folders")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-official", action="store_true")
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step6 start")
    if not args.unified_dir:
        # the object-level scripts read cropped-object features from the
        # detection cache; the classification cache path is inherited only for
        # compatibility, so the archive is a safe default here
        args.unified_dir = C.paths().get("ARCHIVE", "")
        C.log("  --unified-dir not given: passing the archive cache to the "
              "official scripts (object features come from the detection cache)")

    # ---------------- Part A: archived scripts on the unified features
    if not args.skip_official:
        if not args.unified_dir or not os.path.isdir(args.unified_dir):
            C.log("no usable feature dir: Part A skipped")
        else:
            scratch = C.ensure_dir(os.path.join(args.out, "_official"))
            for script, _ in DET_SCRIPTS:
                cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "run_official.py"),
                       "--script", script,
                       "--set", "vfm_feature_cache_dir_cls=%s" % args.unified_dir,
                       "--set", "RESULT_DIR=%s" % scratch]
                C.log("  running %s" % script)
                r = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
                C.log("    exit=%d" % r.returncode)
                if r.returncode != 0:
                    C.log("    stderr tail: %s" % (r.stderr or "")[-600:])
            # collect whatever the scripts produced
            for script, target in DET_SCRIPTS:
                key = "retrieval" if "retrieval" in script else "separability"
                hits = [p for p in glob.glob(os.path.join(scratch, "**", "*.csv"), recursive=True)
                        if key in os.path.basename(p).lower()]
                if hits:
                    shutil.copy2(hits[0], os.path.join(args.out, target))
                    C.log("  collected %s -> %s" % (os.path.basename(hits[0]), target))
                else:
                    C.log("  no %s CSV found under %s" % (key, scratch))

    # ---------------- Part B: class-matched random reference
    if not args.det_root:
        args.det_root = C.default_dataset_root()
    if not os.path.isdir(args.det_root or ""):
        C.log("det root not found (%r): random baseline skipped" % args.det_root)
        C.log("step6 done")
        return 0

    dets = [d for d in sorted(os.listdir(args.det_root))
            if os.path.isdir(os.path.join(args.det_root, d))]
    if not dets:
        C.log("--det-root has no sub-folders: baseline skipped")
        return 0

    rng = np.random.default_rng(args.seed)
    base_rows, diff_rows = [], []
    for d in dets:
        cnt = count_instances(args.det_root, d)
        gal, qry = cnt["gallery"], cnt["query"]
        G = int(sum(gal.values()))
        if G == 0 or not qry:
            C.log("  %s: gallery or query empty (layout=%s), skipped" % (d, cnt["layout"]))
            continue
        # aggregate chance over queries weighted by the query class composition
        tot_q = sum(qry.values())
        r1 = r5 = r10 = 0.0
        ap_mc = 0.0
        for c, nq in qry.items():
            g = int(gal.get(c, 0))
            w = nq / tot_q
            r1 += w * expected_recall(g, G, 1)
            r5 += w * expected_recall(g, G, 5)
            r10 += w * expected_recall(g, G, 10)
            ap_mc += w * expected_ap(g, G, args.draws, rng)
        base_rows.append({"dataset": d, "layout": cnt["layout"],
                          "n_classes": len(gal), "gallery_size": G,
                          "query_size": tot_q,
                          "Recall@1_chance": "%.4f" % r1,
                          "Recall@5_chance": "%.4f" % r5,
                          "Recall@10_chance": "%.4f" % r10,
                          "mAP_chance": "%.4f" % ap_mc,
                          "draws": args.draws, "seed": args.seed})
        C.log("  %s  G=%d  chance R@1=%.3f mAP=%.3f" % (d, G, r1, ap_mc))

    C.write_csv(os.path.join(args.out, "R23_retrieval_random_baseline.csv"), base_rows)

    obs = os.path.join(args.out, "R22_retrieval.csv")
    if os.path.isfile(obs):
        import csv
        with open(obs, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        base = {r["dataset"]: r for r in base_rows}
        for r in rows:
            key = r.get("Dataset") or r.get("dataset")
            if key not in base:
                continue
            for col, bcol in [("Recall@1", "Recall@1_chance"), ("Recall@5", "Recall@5_chance"),
                              ("Recall@10", "Recall@10_chance"), ("mAP", "mAP_chance")]:
                if col in r and r[col]:
                    diff_rows.append({"dataset": key,
                                      "model": r.get("Model") or r.get("model"),
                                      "metric": col,
                                      "observed": r[col],
                                      "chance": base[key][bcol],
                                      "delta": "%.4f" % (float(r[col]) - float(base[key][bcol]))})
        C.write_csv(os.path.join(args.out, "R23b_retrieval_vs_chance.csv"), diff_rows)

    C.log("step6 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
