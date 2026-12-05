#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""D_preproc_sensitivity.py：第 4 步，输入前处理敏感性（原 A_preproc_sensitivity.py）

对应审稿意见「统一 Resize+ImageNet 归一化是否影响结论」。

四个变体，只换「图像→张量」这一步，读出固定不变
------------------------------------------------
    ours       Resize(224, bilinear) + ImageNet mean/std   = 主分析
    bicubic    Resize(224, bicubic)  + ImageNet mean/std   只换插值
    unit       Resize(224, bilinear) + mean=std=0.5        只换归一化
    official   用 checkpoint 自带 processor，不覆盖 image_size
               仅 DINOv3 / ConvNeXt 可用；其余记 not_applicable

为什么这一版必须重跑
--------------------
旧版 `A_preproc_sensitivity.py` 自带一份 `load_model`，对 GFM 走
`init_rsp_model`，那正是 A 证明的「实际赋值 0 个参数」路径。
所以旧 CSV 里 GFM 的四行（AID R3 0.781、HelloRS32 R3 0.811）是在
**随机初始化的 Swin-Tiny** 上算出来的，MTP 两行则是在 train 模式下算的。
现在统一走 common.load()，GFM 是真 Swin-Base、MTP 已 eval。

★ 已知口子：GFM 的输入尺寸是 192（官方 config），其余是 224。
  这是官方口径而非自选，D 的 official 变体对 GFM 记 not_applicable。

用法
----
    python 01_extraction_audit/D_preproc_sensitivity.py --selftest
    python 01_extraction_audit/D_preproc_sensitivity.py --dry-load
    python 01_extraction_audit/D_preproc_sensitivity.py --datasets AID HelloRS32

输出：revision_out/D_preproc_sensitivity.csv
"""
import argparse
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                       # noqa: E402

DEFAULT_MODELS = [
    "DINOv3-ViT-Large-lvd1689m",     # ViT-L，有官方 processor
    "GFM_SwinB",                     # Swin-B（修复后），无 processor
    "MTP_ViT_B_RVSA",                # RVSA（已 eval），无 processor
    "facebook-convnext-large",       # 卷积，有官方 processor
    "RSP-RN-50",                     # 卷积，自定义
]
VARIANTS = ["ours", "bicubic", "unit", "official"]

# selftest 参考值：用归档特征复算，验证指标实现与主稿逐位一致。
# 只用未被加载缺陷污染的模型（DINOv3 / Aerial_SwinB 都是 HF/timm 正常路径）。
REFERENCE = [
    ("DINOv3-ViT-Base-lvd1689m", "AID", 0.1248, 0.2589),
    ("Aerial_SwinB_MI", "AID", 0.1262, 0.2888),
]


def selftest():
    print("=== selftest：用归档特征核对 R1/R3（只验证指标实现）")
    ok, checked = True, 0
    for model, ds, r1_ref, r3_ref in REFERENCE:
        f = os.path.join(common.config.vfm_feature_cache_dir_cls,
                         f"{model}_{ds}_feat.npy")
        if not os.path.exists(f):
            print(f"  [skip] 缺 {os.path.basename(f)}")
            continue
        checked += 1
        r1, r3, h = common.pca_metrics(np.load(f))
        good = abs(r1 - r1_ref) < 2e-3 and abs(r3 - r3_ref) < 2e-3
        ok &= good
        print(f"  {model:32s} {ds:8s} R1 {r1:.4f}/{r1_ref:.4f}  "
              f"R3 {r3:.4f}/{r3_ref:.4f}  H {h:.3f}  -> "
              f"{'PASS' if good else 'FAIL'}")
    if checked == 0:
        print("=== selftest 未执行：一个参考特征文件都没找到")
        print(f"    当前缓存目录：{common.config.vfm_feature_cache_dir_cls}")
        return 2
    print(f"=== selftest {'PASS' if ok else 'FAIL'}（核对 {checked} 项）")
    return 0 if ok else 1


def run(models, datasets, out_path, batch_size):
    key = ["model", "dataset", "variant"]
    done, rows = common.read_done(out_path, key)

    for ds in datasets:
        root = os.path.join(common.config.DATASET_DIR, ds)
        if not os.path.isdir(root):
            print(f"[skip] 数据集缺失 {root}")
            continue
        paths, y, classes = common.list_images(root)
        print(f"\n### {ds}: {len(paths)} 张图, {len(classes)} 类")
        for mk in models:
            if mk not in common.config.VFM_MODELS:
                print(f"  [skip] {mk} 不在 VFM_MODELS")
                continue
            try:
                L = common.load(mk, want_processor=True)
            except Exception as e:                                 # noqa: BLE001
                print(f"  [fail] {mk}: {type(e).__name__}: {e}")
                rows.append(dict(model=mk, dataset=ds, variant="load_error",
                                 note=f"{type(e).__name__}: {e}"))
                continue
            print(f"  {L}")
            for v in VARIANTS:
                if (mk, ds, v) in done:
                    print(f"    {v:9s} 已有结果，跳过")
                    continue
                if v == "official" and L.processor is None:
                    rows.append(dict(model=mk, dataset=ds, variant=v,
                                     note="not_applicable: 无可用 processor"))
                    print(f"    {v:9s} 跳过（无 processor）")
                    continue
                try:
                    X = common.extract(L, paths, batch_size, variant=v)
                    r1, r3, h = common.pca_metrics(X)
                    m, sd = common.knn_top1(X, y)
                    rows.append(dict(model=mk, dataset=ds, variant=v,
                                     R1=round(r1, 4), R3=round(r3, 4),
                                     H_var=round(h, 4),
                                     knn_top1=round(m * 100, 2),
                                     knn_std=round(sd * 100, 2),
                                     feature_dim=int(X.shape[1]),
                                     n_images=int(X.shape[0]),
                                     in_size=L.in_size, note=""))
                    print(f"    {v:9s} R1={r1:.3f} R3={r3:.3f} H={h:.3f} "
                          f"kNN={m * 100:.2f}±{sd * 100:.2f} dim={X.shape[1]}")
                except Exception as e:                             # noqa: BLE001
                    rows.append(dict(model=mk, dataset=ds, variant=v,
                                     note=f"{type(e).__name__}: {e}"))
                    print(f"    {v:9s} 失败: {e}")
            del L
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    common.write_csv(rows, out_path, key)


def main():
    ap = argparse.ArgumentParser(description="第 4 步：输入前处理敏感性")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-load", action="store_true",
                    help="只加载模型、不抽特征，提前暴露导入/权重问题")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="*", default=["AID", "HelloRS32"])
    ap.add_argument("--out", default=os.path.join(common.REPO, "revision_out",
                                                  "D_preproc_sensitivity.csv"))
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    if args.selftest:
        return selftest()
    if not common.preflight():
        return 2
    torch = common.setup_torch()

    if args.dry_load:
        print(f"=== dry-load：只验证加载（device={common.DEVICE}）")
        bad = 0
        for mk in args.models:
            try:
                L = common.load(mk, want_processor=True)
                print(f"  OK   {L}  processor="
                      f"{'yes' if L.processor else 'no'}")
                del L
                torch.cuda.empty_cache()
            except Exception as e:                                 # noqa: BLE001
                bad += 1
                print(f"  FAIL {mk:32s} {type(e).__name__}: {e}")
                traceback.print_exc(limit=3)
        print(f"=== dry-load：{len(args.models) - bad} 通过，{bad} 失败")
        return 0 if bad == 0 else 3

    print(f"device={common.DEVICE} models={len(args.models)} "
          f"datasets={args.datasets}")
    run(args.models, args.datasets, args.out, args.batch_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
