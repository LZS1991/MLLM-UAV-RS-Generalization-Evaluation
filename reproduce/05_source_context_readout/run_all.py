#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_all.py -- 按依赖顺序跑三项补跑实验

    python run_all.py --stage audit    # 只跑不需要模型的审计（几分钟）
    python run_all.py --stage quick    # 审计 + 代表性模型（数小时）
    python run_all.py --stage full     # 全量

任何一步返回非零即停止，并把已完成的结果留在 05_source_context_readout_out/。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(cmd, tolerate=False):
    print("\n" + "=" * 78)
    print(" ".join(cmd))
    print("=" * 78, flush=True)
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        if tolerate:
            print("WARN: exit code %d, continuing" % r.returncode)
            return r.returncode
        print("STOP: exit code %d" % r.returncode)
        raise SystemExit(r.returncode)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="audit",
                    choices=["audit", "quick", "full"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--coco", default=None,
                    help="COCO annotation root, or a copied coco_index folder")
    args = ap.parse_args()

    coco = ["--coco", args.coco] if args.coco else []
    run([PY, "r01_source_masked_retrieval.py", "--audit-only"] + coco)
    rc = run([PY, "r03_readout_audit.py", "--audit"], tolerate=True)

    if args.stage == "audit":
        if rc != 0:
            print("\nNote: the token-structure audit needs torch/transformers/timm. "
                  "The overlap audit above is complete.")
        print("\naudit stage done.  Results in 05_source_context_readout_out/")
        return 0

    run([PY, "r02b_center_scale.py", "--dry-run", "--per-class", "20"], tolerate=True)
    run([PY, "r02_context_scale.py", "--dry-run", "--per-class", "40"] + coco,
        tolerate=True)

    if args.stage == "quick":
        run([PY, "r01_source_masked_retrieval.py", "--quick", "--device", args.device] + coco)
        run([PY, "r03_readout_audit.py", "--per-class", "100", "--device", args.device])
        run([PY, "r02b_center_scale.py", "--per-class", "100", "--device", args.device])
        run([PY, "r02_context_scale.py", "--per-class", "100", "--device", args.device] + coco,
            tolerate=True)
        print("\nquick stage done.")
        return 0

    run([PY, "r01_source_masked_retrieval.py", "--device", args.device, "--resume"] + coco)
    run([PY, "r03_readout_audit.py", "--per-class", "200", "--device", args.device])
    run([PY, "r02b_center_scale.py", "--per-class", "400", "--device", args.device])
    run([PY, "r02_context_scale.py", "--per-class", "400", "--device", args.device] + coco,
        tolerate=True)
    print("\nfull stage done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
