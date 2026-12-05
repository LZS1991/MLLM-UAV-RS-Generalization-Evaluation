"""run_all.py：R20 核验包的总入口。

四个阶段，可单独跑也可全跑：

    audit   元数据审计（秒级）：屏蔽前后正样本保留率
    score   四条件检索打分（14 模型默认 5 draws；20 draws 为高精度档）：需特征
    tables  归档表汇总（秒级）：场景分组、读出审计、有效样本量
    all     依次跑 audit -> tables -> score（把慢的放最后，前面先出结论）

**任一步失败继续跑下一步**，最后汇总 OK/FAIL，因为审稿核验的目标是"哪些结论
站得住、哪些站不住"，中途退出会让人以为后面的都通过了。

用法（PowerShell / bash 通用，路径用绝对路径调本脚本即可）：

    python run_all.py --stage all
    python run_all.py --stage score --models DINOv3-ViT-Base-lvd1689m --draws 5
    python run_all.py --stage tables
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
    ap = argparse.ArgumentParser(description="R20 核验包总入口")
    ap.add_argument("--stage", default="all",
                    choices=("audit", "score", "tables", "all"))
    ap.add_argument("--models", nargs="*", default=None,
                    help="只跑指定 checkpoint（默认 14 个代表）")
    ap.add_argument("--draws", type=int, default=5,
                    help="默认 5 = 论文正文口径；20 = 高精度档")
    ap.add_argument("--draws-equal", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--skip-score", action="store_true",
                    help="all 时跳过慢的 score 阶段")
    args = ap.parse_args(argv)

    plan = []
    if args.stage in ("audit", "all"):
        plan.append(("r20_01-audit", "r20_01_uavdt_retention.py", ["--part", "audit"]))
    if args.stage in ("tables", "all"):
        plan += [
            ("r20_02-scene-grouped", "r20_02_scene_grouped_table.py", []),
            ("r20_03-readout", "r20_03_readout_token_audit.py", []),
            ("r20_04-counts", "r20_04_effective_counts.py", []),
        ]
    if args.stage == "score" or (args.stage == "all" and not args.skip_score):
        extra = ["--part", "score", "--draws", str(args.draws),
                 "--draws-equal", str(args.draws_equal), "--n-boot", str(args.n_boot)]
        if args.models:
            extra += ["--models"] + list(args.models)
        plan.append(("r20_01-score", "r20_01_uavdt_retention.py", extra))

    print("R20 执行计划（%d 步）：" % len(plan))
    for tag, script, extra in plan:
        print("  %-22s %s %s" % (tag, script, " ".join(extra)))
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
        print("  %-24s %-6s %7.1fs" % (tag, "OK" if rc == 0 else "FAIL", dt))
        n_ok += (rc == 0)
    print("\n  %d/%d 步 OK。产物在 %s"
          % (n_ok, len(res), os.path.join(os.path.dirname(HERE),
                                          "07_uavdt_four_condition_out")))
    if n_ok != len(res):
        print("  失败步骤见上。常见原因：r20_04 的 external_finetune(S27) 若报"
              "\n  'missing' 只算缺数据（退出码仍为 0），不会让整步 FAIL；"
              "\n  真正 FAIL 意味着判据数值不符，必须查 T6 的 note 列。")
    return 0 if n_ok == len(res) else 1


if __name__ == "__main__":
    raise SystemExit(main())
