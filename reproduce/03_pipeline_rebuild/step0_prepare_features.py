# -*- coding: utf-8 -*-
"""Step 0 -- inventory the feature cache and gate on coverage.

Two jobs:

1. Resolve every model x dataset cell to one .npy and record its shape and
   sha1 together with its *source* (repaired or archived).
2. Refuse to continue when any of the three re-extracted checkpoints still
   resolves to the archived cache. Silent substitution of an archived file for
   a missing repaired one is exactly how the earlier inconsistency started, so
   it is a hard error here, not a warning.

The optional shadow directory (``--build-unified``) exists only for the archived
official scripts, which read a single flat directory. It is off by default: it
duplicates the whole cache on disk (about 21 GB) and no step in this package
needs it.

Outputs
    R00_features_manifest.csv   per cell: status, source, n, D, sha1, path
    R00_unified_manifest.csv    only with --build-unified
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def source_of(path, repaired_dir):
    try:
        return "repaired" if os.path.commonpath(
            [os.path.abspath(path), os.path.abspath(repaired_dir)]) == os.path.abspath(repaired_dir) else "archived"
    except ValueError:                     # different drives
        return "repaired" if os.path.abspath(path).startswith(os.path.abspath(repaired_dir)) else "archived"


def main():
    ap = C.base_parser("Step 0: inventory the feature cache")
    ap.add_argument("--build-unified", action="store_true",
                    help="also build a flat directory with the repaired features "
                         "shadowing the archived ones (about 21 GB on disk)")
    ap.add_argument("--unified-dir", default=None,
                    help="target of --build-unified (default: <out>/features_unified)")
    ap.add_argument("--copy", action="store_true",
                    help="copy instead of hard-link (needed across drives)")
    args = ap.parse_args()
    if args.unified_dir is None:
        args.unified_dir = os.path.join(args.out, "features_unified")

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step0 start")
    # step0 reports the stale cells itself, so it must not trip the shared guard
    args.allow_stale = True
    feat_dirs, models, datasets = C.resolve_common(args)
    repaired_dir = feat_dirs[0]
    C.log("feature dirs (priority order):")
    for d in feat_dirs:
        C.log("  %s  exists=%s" % (d, os.path.isdir(d)))

    rows, unresolved, stale = [], [], []
    for m in models:
        for d in datasets:
            X, p = C.load_features(feat_dirs, m, d, dtype=np.float32)
            if p is None:
                unresolved.append((m, d))
                rows.append({"model": m, "dataset": d, "status": "missing",
                             "source": "", "n": "", "D": "", "sha1_12": "", "path": ""})
                continue
            src = source_of(p, repaired_dir)
            rows.append({"model": m, "dataset": d, "status": "ok", "source": src,
                         "n": int(X.shape[0]), "D": int(X.shape[1]),
                         "sha1_12": C.sha1_12(p), "path": p})
            if m in C.REPAIRED and src != "repaired":
                stale.append((m, d, p))
            del X

    C.write_csv(os.path.join(args.out, "R00_features_manifest.csv"), rows)
    ok = sum(1 for r in rows if r["status"] == "ok")
    n_rep = sum(1 for r in rows if r["source"] == "repaired")
    C.log("resolved %d / %d cells; %d from the repaired cache"
          % (ok, len(models) * len(datasets), n_rep))

    bad = False
    if unresolved:
        bad = True
        C.log("MISSING CELLS (%d):" % len(unresolved))
        for m, d in unresolved:
            C.log("  %s | %s" % (m, d))
    if stale:
        bad = True
        C.log("STALE CELLS: the following resolved to the ARCHIVED cache even "
              "though the checkpoint was re-extracted (%d):" % len(stale))
        for m, d, p in stale:
            C.log("  %s | %s  ->  %s" % (m, d, p))
        C.log("refusing to continue: an archived file must never stand in for a "
              "repaired one.")
        C.log("re-extract with:")
        C.log("  python 01_extraction_audit/B_reextract.py --resume")
    if bad:
        C.log("step0 FAILED (see messages above)")
        return 2

    dims = {}
    for r in rows:
        dims.setdefault(r["model"], set()).add(r["D"])
    for m, v in dims.items():
        if len(v) > 1:
            C.log("WARNING: feature dimension varies within %s: %s" % (m, sorted(v)))

    if args.build_unified:
        ud = args.unified_dir
        C.ensure_dir(ud)
        n_link = n_copy = 0
        for r in rows:
            dst = os.path.join(ud, "%s_%s_feat.npy" % (r["model"], r["dataset"]))
            if os.path.exists(dst):
                os.remove(dst)
            if not args.copy:
                try:
                    os.link(r["path"], dst)
                    n_link += 1
                    continue
                except OSError:
                    pass
            import shutil
            shutil.copy2(r["path"], dst)
            n_copy += 1
        C.log("unified dir: %s (hardlink %d, copy %d)" % (ud, n_link, n_copy))
        C.write_csv(os.path.join(args.out, "R00_unified_manifest.csv"),
                    [{"model": r["model"], "dataset": r["dataset"],
                      "source": r["source"], "D": r["D"], "n": r["n"]} for r in rows])

    C.log("step0 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
