# -*- coding: utf-8 -*-
"""reset_cache.py -- move the cached features of the three re-extracted
checkpoints aside, so the upstream extraction scripts rebuild them.

Both extraction scripts skip a sample when its .npy already exists, so simply
re-running them would reuse the very features that were extracted with the
broken loader.  The old files have to be out of the way first.

    # see what would move
    python reset_cache.py --what det
    # move it
    python reset_cache.py --what det --apply

    python reset_cache.py --what ms --apply

Nothing is deleted: a directory is renamed to <name>_bak_r21, and the script
refuses to overwrite an existing backup.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

import common as C

TARGETS = ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]

WHAT = {
    # object crops:  <dataset>/<model>/<split>/<class>_feat.npy
    "det": ("00_Step1_VFM_detection_extraction_features", 3),
    # layer-wise:    <dataset>/<model>/<split>/merged_stage_<i>.npy
    "ms": ("00_Step1_VFM_classification_extraction_features_ms", 3),
}


def dirs_for(what):
    name, depth = WHAT[what]
    root = os.path.join(C.CACHE, name) if C.CACHE else ""
    if not root or not os.path.isdir(root):
        raise C.SkipStep("cache directory not found: %s\n%s"
                         % (root or "<no data root>", C.search_report()))
    out = []
    for ds in sorted(os.listdir(root)):
        p = os.path.join(root, ds)
        if not os.path.isdir(p):
            continue
        for m in TARGETS:
            d = os.path.join(p, m)
            if os.path.isdir(d):
                out.append(d)
    return root, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=sorted(WHAT), required=True)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()

    root, found = dirs_for(args.what)
    print("cache root :", root)
    print("model dirs : %d" % len(found))
    if not found:
        raise C.SkipStep(
            "no cached directory for %s under %s -- nothing to reset.\n"
            "Either they were already moved, or the run uses another data root."
            % (", ".join(TARGETS), root))

    moved = 0
    for d in found:
        bak = d + "_bak_r21"
        exists = os.path.isfile(os.path.join(d, "merged_stage_0.npy")) \
            if args.what == "ms" else True
        print("  %-6s %s%s" % ("MOVE" if not os.path.isdir(bak) else "SKIP", d,
                               "" if not os.path.isdir(bak) else "  (backup exists)"))
        if args.apply and not os.path.isdir(bak):
            shutil.move(d, bak)
            moved += 1

    if not args.apply:
        print("\ndry run: %d director%s would be renamed *_bak_r21; "
              "rerun with --apply" % (len(found), "y" if len(found) == 1 else "ies"))
        return 0
    print("\nmoved %d director%s; the extraction script will now rebuild them"
          % (moved, "y" if moved == 1 else "ies"))
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
