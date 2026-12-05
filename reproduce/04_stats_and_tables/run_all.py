# -*- coding: utf-8 -*-
"""Run the 04_stats_and_tables package.

Zero arguments is the normal invocation.  Every step is independent: a step that
lacks its input writes a SKIP line and the run continues, so the package can be
used on a laptop that has only the derived products and on the machine that has
the feature cache.

    python run_all.py                 # everything that this machine supports
    python run_all.py --steps 2 3 4   # selected steps
    python run_all.py --from 3        # step 3 onwards
    python run_all.py --list          # show the step table

Exit code is 0 when no step raised, 2 when at least one did.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable

STEPS = [
    ("0", "s0_release.py", "freeze the corrected feature release, record provenance", "features"),
    ("1", "s1_frechet_robust.py", "Frechet under shared standardisation and equal n", "features"),
    ("2", "s2_geometry.py", "group geometry table and dimension-normalised distance", "derived"),
    ("3", "s3_stats.py", "nested variance components, Type-II shares, family-block tests, one-unit path", "derived"),
    ("4", "s4_association.py", "model-level association table for the downstream-ordering claim", "derived"),
    ("5", "s5_object_retrieval.py", "class-frequency retrieval baseline and same-source audit", "crops"),
    ("6", "s6_grouped_split.py", "source-grouped evaluation and grouping-metadata audit", "crops"),
    ("7", "s7_cka.py", "CKA centering and normalisation check", "features"),
    ("8", "s8_audit.py", "printed value audit against the release", "derived"),
    ("9", "s9_apply_tables.py", "rebuild S13.1 / S13.2 from the release", "derived"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=None)
    ap.add_argument("--from", dest="from_step", default=None)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--apply", action="store_true",
                    help="pass --apply to step 9 so the manuscript tables are overwritten")
    args = ap.parse_args()

    if args.list:
        for sid, script, desc, need in STEPS:
            print("  %-2s %-26s %-70s needs: %s" % (sid, script, desc, need))
        return 0

    todo = [s for s in STEPS if s[0] not in args.skip]
    if args.steps:
        todo = [s for s in STEPS if s[0] in args.steps]
    elif args.from_step:
        idx = [s[0] for s in STEPS].index(args.from_step)
        todo = STEPS[idx:]

    print("=" * 78)
    print("04_stats_and_tables  (%d steps)" % len(todo))
    print("=" * 78)
    # show where things were found once, so a path problem is visible up front
    subprocess.run([PY, os.path.join(HERE, "check_paths.py")], cwd=HERE)
    marker = os.path.join(
        os.environ.get("R15_OUT") or os.path.join(os.path.dirname(HERE),
                                                  "04_stats_and_tables_out"),
        "_skipped.txt")
    if os.path.isfile(marker):
        os.remove(marker)          # so the summary reflects this run only
    t0_all = time.time()
    failed = []
    for sid, script, desc, need in todo:
        path = os.path.join(HERE, script)
        if not os.path.isfile(path):
            print("[%s] MISSING %s" % (sid, script))
            failed.append(sid)
            continue
        cmd = [PY, path]
        if sid == "9" and args.apply:
            cmd.append("--apply")
        t0 = time.time()
        print("\n[%s] %s -- %s" % (sid, script, desc))
        r = subprocess.run(cmd, cwd=HERE)
        dt = time.time() - t0
        if r.returncode != 0:
            print("[%s] FAILED rc=%d after %.1fs" % (sid, r.returncode, dt))
            failed.append(sid)
        else:
            print("[%s] ok (%.1fs)" % (sid, dt))
    print("\n" + "=" * 78)
    skipped = []
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    skipped.append(line.split("\t")[0])
        skipped = list(dict.fromkeys(skipped))
    if skipped:
        print("skipped (input not on this machine): %s" % ", ".join(skipped))
        print("  details in 04_stats_and_tables_out/_skipped.txt")
    if failed:
        print("failed steps: %s" % ", ".join(failed))
        return 2
    print("all requested steps completed in %.1fs" % (time.time() - t0_all))
    return 0


if __name__ == "__main__":
    sys.exit(main())
