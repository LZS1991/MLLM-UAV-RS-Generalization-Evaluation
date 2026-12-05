# -*- coding: utf-8 -*-
"""Run the whole 03_pipeline_rebuild pipeline.

Every path is derived from the repository's utils/config.py, so no argument is
required. Optional overrides go through environment variables:

    R13_OUT           output directory      (default <repo>/03_pipeline_rebuild_out)
    R13_DATASET_DIR   image dataset root    (default Config().DATASET_DIR)
    R13_ARCHIVE       archived feature cache
    R13_REPAIRED      repaired feature cache

Usage
-----
    python 03_pipeline_rebuild/run_all.py                  # all steps
    python 03_pipeline_rebuild/run_all.py --dry            # print, do not run
    python 03_pipeline_rebuild/run_all.py --steps 1 2 3    # only these
    python 03_pipeline_rebuild/run_all.py --from 3         # step 3 onwards
    python 03_pipeline_rebuild/run_all.py --skip 3 6       # everything but these
    python 03_pipeline_rebuild/run_all.py --force          # ignore the preflight gate

Steps
-----
    0  inventory + unified feature directory
    1  PCA geometry + Frechet
    2  SEP
    3  CKA
    4  clustering + k-NN
    5  layer-wise
    6  object-level + random baseline
    7  statistics
    8  aggregate + diff against the manuscript
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

STEPS = [
    (0, "step0_prepare_features.py", "inventory + unified feature dir"),
    (1, "step1_pca_frechet.py", "PCA geometry + Frechet"),
    (2, "step2_sep.py", "SEP"),
    (3, "step3_cka.py", "CKA"),
    (4, "step4_clustering_knn.py", "clustering + k-NN"),
    (5, "step5_layerwise.py", "layer-wise"),
    (6, "step6_object_level.py", "object-level + chance baseline"),
    (7, "step7_statistics.py", "statistics"),
    (8, "step8_aggregate_report.py", "aggregate + diff"),
]


def parse_ints(vals):
    out = set()
    for v in vals:
        if "-" in v:
            a, b = v.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(v))
    return out


def main(argv):
    sys.argv = [argv[0]] + argv[1:]
    dry = "--dry" in argv
    force = "--force" in argv
    steps_arg, from_arg, skip_arg = None, None, None
    rest = []
    it = iter(range(len(argv)))
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--done":
            i += 1
        elif a == "--steps":
            i += 1
            steps_arg = []
            while i < len(argv) and not argv[i].startswith("--"):
                steps_arg.append(argv[i])
                i += 1
        elif a == "--from":
            i += 1
            from_arg = int(argv[i])
            i += 1
        elif a == "--skip":
            i += 1
            skip_arg = []
            while i < len(argv) and not argv[i].startswith("--"):
                skip_arg.append(argv[i])
                i += 1
        elif a in ("--dry", "--force"):
            i += 1
        elif a in ("-h", "--help"):
            print(__doc__)
            return 0
        else:
            rest.append(a)
            i += 1

    if C.preflight() != 0 and not (dry or force):
        print("[run_all] preflight failed; fix the MISS lines above.")
        print("          set R13_* environment variables or run step0 alone first.")
        return 2

    todo = [s for s in STEPS]
    if steps_arg:
        keep = parse_ints(steps_arg)
        todo = [s for s in todo if s[0] in keep]
    if from_arg is not None:
        todo = [s for s in todo if s[0] >= from_arg]
    if skip_arg:
        drop = parse_ints(skip_arg)
        todo = [s for s in todo if s[0] not in drop]

    out = C.default_out_dir()
    C.ensure_dir(out)
    logdir = C.ensure_dir(os.path.join(out, "logs"))

    print("=" * 72)
    print("03_pipeline_rebuild pipeline: %d step(s)" % len(todo))
    print("output: %s" % out)
    print("=" * 72)

    t0 = time.time()
    for idx, (num, script, desc) in enumerate(todo, 1):
        cmd = [sys.executable, os.path.join(HERE, script)] + rest
        print("\n[%d/%d] step%d  %-30s %s" % (idx, len(todo), num, script, desc))
        print("        " + " ".join(cmd))
        if dry:
            continue
        logp = os.path.join(logdir, "step%d.log" % num)
        with open(logp, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    errors="replace", bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                lf.write(line)
            proc.wait()
        print("        exit=%d  elapsed %.1f min  log=%s"
              % (proc.returncode, (time.time() - t0) / 60.0, os.path.basename(logp)))
        if proc.returncode != 0:
            print("[run_all] step%d failed; stopping. See %s" % (num, logp))
            return proc.returncode

    print("\n" + "=" * 72)
    print("done in %.1f min" % ((time.time() - t0) / 60.0))
    print("next: open %s" % os.path.join(out, "R32_diff_vs_manuscript.md"))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
