#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_all.py：按 A→B→C→D→E 顺序跑完整条流水线

路径全部由 utils/config.py 按 os.name 决定，这里不需要任何路径参数。

用法
----
    python 01_extraction_audit/run_all.py                # 全部五步
    python 01_extraction_audit/run_all.py --steps A B C  # 只跑某几步
    python 01_extraction_audit/run_all.py --steps D E --de-datasets AID
    python 01_extraction_audit/run_all.py --dry          # 只打印将执行的命令
    python 01_extraction_audit/run_all.py --check        # 只查路径，不跑实验

想逐步手动跑、或者要在另一台机器上跑，看 COMMANDS.md。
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

# 先解析参数再导入 common，这样路径覆盖能在 import 时生效
ORDER = ["A", "B", "C", "D", "E"]
DATASETS_ALL = ["UCMerced_LandUse", "AID", "Million_AID", "HelloRS32",
                "NWPU-RESISC45", "MLRSNetDataset"]

# 各步粗估耗时（分钟）。本机实测吞吐：GFM 247 / MTP-B 112 / MTP-L 51 张每秒。
# B 共 175,563 张 × 3 模型；D/E 用 AID+HelloRS32 共 22,802 张。
ETA_MIN = {"A": 2, "B": 130, "C": 30, "D": 60, "E": 40}

def build(step, args, py):
    if step == "A":
        return [py, "-u", os.path.join(HERE, "A_audit_loaders.py")]
    if step == "B":
        cmd = [py, "-u", os.path.join(HERE, "B_reextract.py"),
               "--datasets", *args.b_datasets, "--resume"]
        if args.overwrite:
            cmd.append("--overwrite")
        return cmd
    if step == "C":
        return [py, "-u", os.path.join(HERE, "C_check_metrics.py"), "--determinism"]
    if step == "D":
        return [py, "-u", os.path.join(HERE, "D_preproc_sensitivity.py"),
                "--datasets", *args.de_datasets]
    if step == "E":
        return [py, "-u", os.path.join(HERE, "E_readout_sensitivity.py"),
                "--datasets", *args.de_datasets]
    raise ValueError(step)


def main():
    ap = argparse.ArgumentParser(
        description="A→E 全流程（换机器用 --data-root 等参数指路径）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n  python run_all.py --check\n"
               "  python run_all.py --steps A B C")
    ap.add_argument("--steps", nargs="*", default=ORDER, choices=ORDER,
                    help="只跑指定步，默认 A B C D E")
    ap.add_argument("--check", action="store_true",
                    help="只做路径体检，不跑实验")
    ap.add_argument("--dry", action="store_true", help="只打印命令")
    ap.add_argument("--python", default=sys.executable,
                    help="子步骤用的解释器（默认当前解释器）")
    ap.add_argument("--overwrite", action="store_true",
                    help="B 跑完直接覆盖归档（默认只写 _repaired）")
    ap.add_argument("--b-datasets", nargs="*", default=DATASETS_ALL,
                    help="B 用哪些数据集，默认全部六个")
    ap.add_argument("--de-datasets", nargs="*", default=["AID", "HelloRS32"],
                    help="D/E 两个敏感性实验用哪些数据集")
    args = ap.parse_args()

    import common                                                   # noqa: E402

    steps = [s for s in ORDER if s in args.steps]
    if not steps:
        print("[FATAL] --steps 为空")
        return 2

    print("=" * 78)
    print(f"01_extraction_audit 全流程   {dt.datetime.now():%Y-%m-%d %H:%M:%S}")
    print("=" * 78)
    print("体检：")
    ok = common.preflight()
    if args.check:
        return 0 if ok else 2
    if not ok:
        return 2

    print(f"\n解释器   {args.python}")
    print(f"设备     {'cuda' if _has_cuda() else 'cpu'}")
    print(f"步骤     {' → '.join(steps)}")
    print(f"B 数据集 {' '.join(args.b_datasets)}")
    print(f"D/E 数据集 {' '.join(args.de_datasets)}")
    print(f"覆盖归档 {args.overwrite}")
    tot = sum(ETA_MIN[s] for s in steps)
    print(f"预计耗时 约 {tot} 分钟（{tot / 60:.1f} 小时）\n")

    log_dir = os.path.join(REPO, "revision_out", "run_all_logs")
    os.makedirs(log_dir, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    master = os.path.join(log_dir, f"run_all_{stamp}.log")

    results, t_start = [], time.time()
    for i, step in enumerate(steps, 1):
        cmd = build(step, args, args.python)
        print("-" * 78)
        print(f"[{i}/{len(steps)}] 步骤 {step}   已用 "
              f"{(time.time() - t_start) / 60:.0f} 分钟")
        print("  " + " ".join(cmd))
        if args.dry:
            results.append((step, "-", 0, 0.0))
            continue

        step_log = os.path.join(log_dir, f"{stamp}_{step}.log")
        t0 = time.time()
        with open(step_log, "w", encoding="utf-8") as fh:
            fh.write(f"# {step}  {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n")
            fh.write("# " + " ".join(cmd) + "\n\n")
            fh.flush()
            rc = subprocess.Popen(cmd, cwd=REPO, stdout=fh,
                                  stderr=subprocess.STDOUT).wait()
        dur = (time.time() - t0) / 60
        print(f"  → 返回码 {rc}，耗时 {dur:.0f} 分钟")
        print(f"    日志 {step_log}")
        results.append((step, step_log, rc, dur))

    total = (time.time() - t_start) / 60
    print("=" * 78)
    print(f"汇总   总耗时 {total:.0f} 分钟")
    print("=" * 78)
    lines = []
    for step, log, rc, dur in results:
        flag = "OK" if rc == 0 else ("CRITICAL" if step in ("A", "B") else "WARN")
        line = f"{step}  {flag:9s} rc={rc}  {dur:5.1f} 分钟  {log}"
        print("  " + line)
        lines.append(line)

    with open(master, "w", encoding="utf-8") as fh:
        fh.write(f"# run_all {dt.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        fh.write(f"# steps={' '.join(steps)}\n")
        fh.write(f"# interpreter={args.python}\n")
        fh.write(f"# total_minutes={total:.0f}\n\n")
        fh.write("\n" + "\n".join(lines) + "\n")
    print(f"\n主日志 {master}")

    print("\n回传以下四张表即可（不要传特征文件，约 1.5 GB）：")
    for f, note in [("C_metrics_delta.csv", "18 行，旧值/新值/位移"),
                    ("C_determinism.csv", "必须全 OK"),
                    ("D_preproc_sensitivity.csv", "前处理敏感性"),
                    ("E_readout_sensitivity.csv", "读出敏感性")]:
        print(f"  revision_out/{f:28s} {note}")
    return 0 if all(r[2] == 0 for r in results) else 1


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:                                              # noqa: BLE001
        return False


if __name__ == "__main__":
    sys.exit(main())
