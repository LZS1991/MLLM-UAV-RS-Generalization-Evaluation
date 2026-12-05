#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B_reextract.py：第 2 步，用修正后的加载路径重抽特征

A 已经证明归档的 GFM / MTP 特征不可用。这一步把它们重抽出来。

安全设计
--------
* 默认写到 `<原缓存目录>_repaired/`，**不动归档**
* `--overwrite` 才写回原目录，且先把旧文件备份为 `.bak_trainmode`
* 写完立刻回读形状校验
* 全程记 sha1 与「与旧特征的最大绝对差」

用法
----
    # 1) 小样试跑（3–5 分钟，先确认数值与 A 的结论一致）
    python 01_extraction_audit/B_reextract.py --models GFM_SwinB \\
        --datasets UCMerced_LandUse

    # 2) 全量
    python 01_extraction_audit/B_reextract.py

    # 3) 确认 D 的体检数值后可覆盖归档
    python 01_extraction_audit/B_reextract.py --overwrite

预期（UCMerced_LandUse，2100 图，与论文同口径）
------------------------------------------------
    GFM_SwinB        R3 0.576 → 0.790   H 3.002 → 1.699   k-NN 28.0 → 55.5
    MTP_ViT_B_RVSA   R3 0.609 → 0.707   H 2.843 → 2.099   k-NN 35.7 → 46.6
    MTP_ViT_L_RVSA   R3 0.567 → 0.697   H 3.176 → 2.192   k-NN 37.0 → 48.1
"""
import argparse
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                       # noqa: E402

DEFAULT_MODELS = ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]


def main():
    ap = argparse.ArgumentParser(description="第 2 步：修复后重抽特征")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="*", default=common.config.CLS_IMAGE_NAMES)
    ap.add_argument("--overwrite", action="store_true",
                    help="写回原缓存目录（旧文件先备份为 .bak_trainmode）")
    ap.add_argument("--resume", action="store_true",
                    help="跳过目标目录里已存在且行数正确的特征（全量要跑几小时，"
                         "中途断了用这个接着跑）")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mae-repeats", type=int, default=1,
                    help="ViT-MAE 类模型的重复前向次数（其遮挡随机，建议 >1）")
    args = ap.parse_args()

    if not common.preflight():
        return 2
    torch = common.setup_torch()

    src = common.config.vfm_feature_cache_dir_cls
    dst = src if args.overwrite else src.rstrip("/\\") + "_repaired"
    os.makedirs(dst, exist_ok=True)
    print(f"\ndevice={common.DEVICE}")
    print(f"源   {src}")
    print(f"目标 {dst}   overwrite={args.overwrite}\n")

    rows = []
    for mk in args.models:
        if mk not in common.config.VFM_MODELS:
            print(f"[skip] {mk} 不在 VFM_MODELS")
            continue
        print(f"=== {mk}")
        try:
            L = common.load(mk)
            print(f"    {L}")
            if L.note:
                print(f"    注：{L.note}")
        except Exception as e:                                     # noqa: BLE001
            print(f"    [FAIL] 加载失败: {type(e).__name__}: {e}")
            rows.append(dict(model=mk, dataset="-", status=f"LOAD_FAIL: {e}"))
            continue

        for ds in args.datasets:
            root = os.path.join(common.config.DATASET_DIR, ds)
            if not os.path.isdir(root):
                print(f"  [skip] 数据集缺失 {root}")
                continue
            paths, y, cls = common.list_images(root)
            if not paths:
                print(f"  [skip] {ds} 枚举到 0 张图（检查扩展名白名单）")
                continue

            f_out = os.path.join(dst, f"{mk}_{ds}_feat.npy")
            if args.resume and os.path.exists(f_out):
                old = np.load(f_out, mmap_mode="r")
                if old.shape[0] == len(paths):
                    print(f"  {ds:18s} 已有 {old.shape}，跳过"
                          f"（sha1={common.sha1(f_out)}）")
                    rows.append(dict(model=mk, dataset=ds, status="SKIP",
                                     n=len(paths), D=int(old.shape[1]),
                                     sha1=common.sha1(f_out), note="resume"))
                    continue
                print(f"  {ds:18s} 已有文件行数 {old.shape[0]} ≠ {len(paths)}，重抽")

            F = common.extract(L, paths, args.batch_size,
                               mae_repeats=args.mae_repeats)
            if F.shape[0] != len(paths):
                raise RuntimeError(f"{mk} {ds} 行数不符 "
                                   f"{F.shape[0]} vs {len(paths)}")

            bak = f_out + ".bak_trainmode"
            if args.overwrite and os.path.exists(f_out) and not os.path.exists(bak):
                shutil.copy2(f_out, bak)
            np.save(f_out, F)

            note = ""
            if os.path.exists(bak):
                A = np.load(bak)
                note = (f"vs 旧 max|Δ|={float(np.abs(A - F).max()):.4f}"
                        if A.shape == F.shape else f"vs 旧 形状不符 {A.shape}")
            chk = np.load(f_out)
            assert chk.shape == F.shape, "回读形状不符"

            s = common.sha1(f_out)
            print(f"  {ds:18s} n={len(paths):6d} {F.shape}  sha1={s}  {note}")
            rows.append(dict(model=mk, dataset=ds, status="OK", n=len(paths),
                             D=int(F.shape[1]), sha1=s, note=note))

        del L
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = os.path.join(common.REPO, "revision_out",
                       "B_reextract_overwrite.csv" if args.overwrite
                       else "B_reextract.csv")
    common.write_csv(rows, out, ["model", "dataset"])
    print("\n下一步：python 01_extraction_audit/C_check_metrics.py"
          + ("" if args.overwrite else " --feat-dir " + dst))
    return 0


if __name__ == "__main__":
    sys.exit(main())
