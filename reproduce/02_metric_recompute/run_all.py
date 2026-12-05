#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_all.py：按顺序跑 r01→r06

    python 02_metric_recompute/run_all.py                # 全部
    python 02_metric_recompute/run_all.py --steps r01 r04
    python 02_metric_recompute/run_all.py --dry

每步独立子进程，日志落 02_metric_recompute_out/logs/。
失败不中断（r03 依赖 r02 的 Fréchet 列时会自动回落，见各脚本 docstring）。
"""
import argparse
import datetime as dt
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ORDER = ["r01", "r02", "r03", "r04", "r05", "r06"]
NAME = {
    "r01": "r01_official_knn.py",
    "r02": "r02_cka_update.py",
    "r03": "r03_frechet_unified.py",
    "r04": "r04_icc_typeii.py",
    "r05": "r05_path_a.py",
    "r06": "r06_build_tables.py",
}
ETA = {"r01": 25, "r02": 40, "r03": 60, "r04": 5, "r05": 3, "r06": 8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=ORDER, choices=ORDER)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    steps = [s for s in ORDER if s in args.steps]
    print("=" * 74)
    print(f"02_metric_recompute   {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 74)
    print(f"解释器 {args.python}")
    print(f"步骤   {' → '.join(steps)}")
    print(f"预计   约 {sum(ETA[s] for s in steps)} 分钟\n")

    logdir = os.path.join(HERE, "..", "02_metric_recompute_out", "logs")
    logdir = os.path.abspath(logdir)
    os.makedirs(logdir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    res = []
    t0 = time.time()
    for i, s in enumerate(steps, 1):
        cmd = [args.python, "-u", os.path.join(HERE, NAME[s])]
        print("-" * 74)
        print(f"[{i}/{len(steps)}] {s}  {NAME[s]}   "
              f"已用 {(time.time() - t0) / 60:.0f} 分钟")
        if args.dry:
            print("  " + " ".join(cmd))
            res.append((s, 0, 0.0))
            continue
        log = os.path.join(logdir, f"{stamp}_{s}.log")
        t = time.time()
        # 关键：逐行透传，边写日志边打到控制台。
        # 之前用 subprocess.call(stdout=fh) 会等到进程结束才有输出，长步骤看起来像卡死。
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            fh.write("# " + " ".join(cmd) + "\n\n")
            fh.flush()
            # 子进程强制 UTF-8 输出：Windows 控制台默认 GBK，
            # 子进程写 GBK、父进程按 UTF-8 解码会出现乱码（日志里已出现过）。
            env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
            proc = subprocess.Popen(
                cmd, cwd=REPO, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
                encoding="utf-8", errors="replace", env=env)
            for line in proc.stdout:
                fh.write(line)
                fh.flush()
                sys.stdout.write(line)
                sys.stdout.flush()
            rc = proc.wait()
        dur = (time.time() - t) / 60
        print(f"  → rc={rc}  {dur:.0f} 分钟  日志 {os.path.basename(log)}")
        if rc != 0:
            try:
                tail = open(log, encoding="utf-8", errors="replace").read()
                tail = [ln for ln in tail.splitlines() if ln.strip()][-12:]
                print("  ---- 日志尾部 ----")
                for ln in tail:
                    print("  | " + ln[:150])
                print("  ------------------")
            except Exception as e:                                 # noqa: BLE001
                print(f"  （读日志失败：{e}）")
        res.append((s, rc, dur))

    print("=" * 74)
    print(f"汇总  总 {(time.time() - t0) / 60:.0f} 分钟")
    for s, rc, dur in res:
        print(f"  {s}  {'OK ' if rc == 0 else 'FAIL'}  rc={rc}  {dur:.0f} 分钟")
    print("\n接下来看：")
    print("  R04_icc.csv            家族 ICC（回答审稿人第 1 条）")
    print("  R03_quadrant_changes.csv  四象限迁移（回答第 2 条）")
    print("  R06_group_metrics.csv  九组新值（答第 4 条）")
    print("  R05_path_a.csv         Path-a 新口径（答第 3 条 S31）")
    return 0 if all(r[1] == 0 for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
