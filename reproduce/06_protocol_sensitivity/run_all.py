#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_all.py -- 按依赖顺序调度 r19_* 脚本

分两个阶段
----------
    cpu   不需要 GPU / torch：r19_00 自检、r19_03 方差、r19_04 关联、r19_05 分组
    gpu   需要 torch + 权重：r19_01 序列屏蔽检索、r19_02 读出清单、r19_06 裁剪链路

    --stage all 先跑 cpu 再跑 gpu。

失败即停，并打印"下一步该做什么"。所有参数（--out / --resume / --device /
--seed / --quick）透传给子脚本。

用法
----
    python run_all.py --stage cpu
    python run_all.py --stage gpu --device cuda --resume
    python run_all.py --stage all --out ../06_protocol_sensitivity_out
    python run_all.py --stage cpu --dry-run

注意
----
`--resume` 只对 r19_01 有效（r19_01 会把已完成的 (model,dataset) 记进缓存）；
其它脚本天生幂等，重跑会覆盖同名产物。r19_05 的 `--reuse-hash` 默认开启，
哈希缓存会复用，重跑不再重新解码图像。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable or "python"

CPU_STEPS = [
    ("r19_00_common.py", "路径自检 + chance 公式自检", []),
    ("r19_03_variance_specs.py", "方差分解四规格 + LOFO 诊断", ["--lofo"]),
    ("r19_04_assoc_robust.py", "几何-效用关联稳健性", []),
    ("r19_05_scene_grouped.py", "近重复分组 + 跨数据集迁移", ["--reuse-hash"]),
]
GPU_STEPS = [
    ("r19_02_readout_manifest.py", "读出验收清单（需 torch）", []),
    ("r19_01_series_masked.py", "序列屏蔽检索主表（需 torch）", []),
    ("r19_06_crop_task_link.py", "裁剪几何 -> 任务分数（需 torch）", []),
]

NEXT = {
    "r19_00_common.py": "先修路径：设 R19_DATA / R19_FEAT_DET / R19_OUT（见 README 环境变量表）",
    "r19_02_readout_manifest.py":
        "本机若无 torch，改用 `python r19_02_readout_manifest.py --dry-run` 只产出预期配置；"
        "有 torch 时若报 OOM，降 --per-class 到 1 或换 --device cpu",
    "r19_01_series_masked.py":
        "先跑 `--dry-run` 看规模；DOTA/VisDrone 全量很慢，加 `--quick`（每类 300 查询）；"
        "报 `COCO <missing>` 时设 R19_COCO 指向 OriginData_COCO_format",
    "r19_06_crop_task_link.py":
        "报 OOM 时降 --per-class / --gallery-per-class；报权重缺失时该 checkpoint 会被 SKIP，"
        "看 T6_crop_task.csv 少了哪个模型",
    "r19_03_variance_specs.py":
        "报 TABLES <missing> 时设 R19_TABLES 指向 supporting_materials/tables",
    "r19_04_assoc_robust.py":
        "报 TABLES <missing> 时设 R19_TABLES；`T4_assoc_perdataset.csv` 为空说明"
        "S20.5 与 per_dataset 表的模型名对不上",
    "r19_05_scene_grouped.py":
        "首次运行要解 17.5 万张图（约 10--15 分钟）；之后 --reuse-hash 直接复用。"
        "内存不足时加 --max-per-class 100",
}


def run(script, label, extra, passthrough, env):
    path = os.path.join(HERE, script)
    if not os.path.isfile(path):
        return False, "脚本不存在: %s" % script
    cmd = [PY, path] + list(extra) + list(passthrough)
    print("\n" + "=" * 78, flush=True)
    print("[%s] %s  --  %s" % (time.strftime("%H:%M:%S"), script, label), flush=True)
    print("  " + " ".join(cmd), flush=True)
    print("=" * 78, flush=True)
    t0 = time.time()
    try:
        rc = subprocess.call(cmd, cwd=HERE, env=env)
    except KeyboardInterrupt:
        return False, "用户中断"
    dt = time.time() - t0
    print("\n[%s] %s 结束，返回码 %d，用时 %.1f 分钟"
          % (time.strftime("%H:%M:%S"), script, rc, dt / 60.0), flush=True)
    if rc != 0:
        return False, "返回码 %d（用时 %.1f 分钟）" % (rc, dt / 60.0)
    return True, "%.1f 分钟" % (dt / 60.0)


def main():
    ap = argparse.ArgumentParser(description="r19 补跑代码包的统一调度")
    ap.add_argument("--stage", default="cpu", choices=("cpu", "gpu", "all"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*", default=None,
                    help="只跑这些脚本名（前缀匹配）")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="任一步失败即停止（默认继续跑完其余步骤，末尾汇总）")
    args = ap.parse_args()

    passthrough = []
    if args.out:
        passthrough += ["--out", args.out]
    if args.seed is not None:
        passthrough += ["--seed", str(args.seed)]
    if args.dry_run:
        passthrough += ["--dry-run"]

    steps = []
    if args.stage in ("cpu", "all"):
        steps += CPU_STEPS
    if args.stage in ("gpu", "all"):
        steps += GPU_STEPS
    if args.only:
        steps = [s for s in steps if any(s[0].startswith(p) for p in args.only)]
    if not steps:
        print("没有要跑的步骤")
        return 0

    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    log = []
    for script, label, extra in steps:
        pas = list(passthrough)
        if script.startswith("r19_01"):
            if args.quick:
                pas.append("--quick")
            if args.resume:
                pas.append("--resume")
            if args.device:
                pas += ["--device", args.device]
        if script.startswith("r19_06") and args.device:
            pas += ["--device", args.device]
        if script.startswith("r19_02") and args.device:
            pas += ["--device", args.device]
        if script.startswith("r19_00") and args.dry_run:
            pas = []
        ok, msg = run(script, label, extra, pas, env)
        log.append((script, ok, msg))
        if not ok:
            print("\n" + "-" * 78)
            print("%s 失败（%s）" % (script, msg))
            print("下一步：%s" % NEXT.get(script, "查看上面的 traceback"))
            if args.stop_on_error:
                print("已按 --stop-on-error 停止。")
                print("-" * 78)
                _summary(log)
                return 1
            print("继续执行其余步骤（加 --stop-on-error 可改为失败即停）。")
            print("-" * 78)

    _summary(log)
    return 0 if all(ok for _s, ok, _m in log) else 1


def _summary(log):
    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    for script, ok, msg in log:
        print("  %-32s %-6s %s" % (script, "OK" if ok else "FAIL", msg))
    print("")
    print("产物目录：$R19_OUT（默认 ../06_protocol_sensitivity_out）")
    print("回填对照表见 README.md 的\"哪些论文数字需要回填\"一节")


if __name__ == "__main__":
    raise SystemExit(main())
