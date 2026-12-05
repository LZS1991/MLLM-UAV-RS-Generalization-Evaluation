"""run_all.py：R21 核验包总入口。

三个阶段：

    fast  逐序列分解 + 七组台账 + 报告骨架（秒级，不依赖 VisDrone）
    vsd   VisDrone 三条件（慢，见 README 的耗时表）
    all   依次 meta -> fast -> vsd -> report（慢的放最后，前面先出结论）

**任一步失败继续跑下一步**，最后汇总 OK/FAIL：核验的目标是"哪些结论站得住"，
中途退出会让人以为后面的都通过了。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def run(tag, script, extra=()):
    cmd = [PY, os.path.join(HERE, script)] + list(extra)
    print("\n" + "=" * 78)
    print("[%s] %s" % (time.strftime("%H:%M:%S"), " ".join([script] + list(extra))))
    print("=" * 78, flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=HERE).returncode
    dt = time.time() - t0
    print("[%s] %s -> %s（%.1fs）"
          % (time.strftime("%H:%M:%S"), tag, "OK" if rc == 0 else "FAIL rc=%d" % rc, dt),
          flush=True)
    return tag, rc, dt


def main(argv=None):
    ap = argparse.ArgumentParser(description="R21 核验包总入口")
    ap.add_argument("--stage", default="all", choices=("fast", "vsd", "report", "all"))
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--subset6", action="store_true",
                    help="VisDrone 只跑 6 个代表（机时不足的降级档，报告须标注）")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--skip-vsd", action="store_true")
    args = ap.parse_args(argv)

    plan = []
    if args.stage in ("fast", "all"):
        plan.append(("r21_01-meta", "r21_01_visdrone_three_condition.py",
                     ["--part", "meta"]))
        plan.append(("r21_02-series", "r21_02_per_series.py", []))
        plan.append(("r21_03-groups", "r21_03_group_inventory.py", []))
    if (args.stage == "vsd") or (args.stage == "all" and not args.skip_vsd):
        extra = ["--part", "both", "--draws", str(args.draws)]
        if args.models:
            extra += ["--models"] + list(args.models)
        elif args.subset6:
            extra.append("--subset6")
        plan.append(("r21_01-vsd", "r21_01_visdrone_three_condition.py", extra))
    if args.stage in ("report", "fast", "all"):
        plan.append(("r21_04-report", "r21_04_report.py", []))

    print("R21 执行计划（%d 步）：" % len(plan))
    for tag, script, extra in plan:
        print("  %-16s %s %s" % (tag, script, " ".join(extra)))
    print("  python = %s" % PY)

    res = []
    t0 = time.time()
    for tag, script, extra in plan:
        res.append(run(tag, script, extra))
    print("\n" + "=" * 78)
    print("汇总（总用时 %.1fs）" % (time.time() - t0))
    print("=" * 78)
    n_ok = 0
    for tag, rc, dt in res:
        print("  %-18s %-6s %8.1fs" % (tag, "OK" if rc == 0 else "FAIL", dt))
        n_ok += (rc == 0)
    print("\n  %d/%d 步 OK。产物在 %s"
          % (n_ok, len(res), os.path.join(os.path.dirname(HERE), "08_cross_dataset_controls_out")))
    if n_ok != len(res):
        print("  失败步骤见上；注意 r21_01 若报 'MISSING VisDrone 特征' 属于数据问题，"
              "\n  不是判据失败——先确认 FEAT_DET 下有 VisDrone 的特征目录。")
    return 0 if n_ok == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
