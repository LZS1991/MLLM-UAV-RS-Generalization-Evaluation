#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E_readout_sensitivity.py：第 5 步，特征读出敏感性（原 C_readout_sensitivity.py）

对应审稿意见的后半句：不只前处理要测，**读出方式**也要测。
D 里读出是固定的（这样差异才能归到前处理），所以单独用 E 补这一项。

三种读出，同一次前向
--------------------
    cls         第 0 个 token（仅 token 序列含 CLS 的模型）
    patch_mean  跳过 CLS（DINOv3 还跳 4 个 register）后取 patch 均值 = 主分析
    all_mean    对**全部** token 取均值
    pooled      输出本就是池化向量（ConvNeXt 等），作为对照

`all_mean` 不是凑数：现有管线在 3 维输出上执行的正是 `mean(dim=1)`，
对 BEiT 与 MTP 这类**把 CLS 放在第 0 位**的模型，等于把 CLS 一起平均进去了。

为什么这一版必须重跑
--------------------
旧版 `C_readout_sensitivity.py` 自带一份 `load_model`，MTP 走
`init_mtp_vit_model` 后没有 `.eval()`（drop_path=0.3），
所以旧 CSV 里 MTP 的 6 个 (dataset, readout) 组合各有**两份互相冲突的值**
那是两次运行被追加进同一文件的结果（旧的续跑判据把 NaN 当字符串，
`done` 集合恒为空，每次都全量重算并追加）。现在 common.read_done/write_csv
已按 `pd.isna` 判空并按主键去重。

★ 与旧版的另一处差异：Swin 家族（含 GFM）token 序列是纯 patch 网格、**没有 CLS**，
  旧版会对它算一个假的 `cls`（实为第一个 patch）并把 `patch_mean`
  算成「丢掉第一个 patch」。现在 `common.Loaded.has_cls / n_prefix` 显式声明，
  无 CLS 的模型只报 `pooled`。

用法
----
    python 01_extraction_audit/E_readout_sensitivity.py --dry-load
    python 01_extraction_audit/E_readout_sensitivity.py --selftest
    python 01_extraction_audit/E_readout_sensitivity.py --datasets AID HelloRS32

输出：revision_out/E_readout_sensitivity.csv
"""
import argparse
import os
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                       # noqa: E402

DEFAULT_MODELS = [
    "DINOv3-ViT-Large-lvd1689m",     # ViT-L，CLS + 4 registers
    "DINOv3-ViT-Base-lvd1689m",      # ViT-B，同上
    "MTP_ViT_B_RVSA",                # ViT-B + RVSA，CLS（修复后已 eval）
    "microsoft-beit-base",           # ViT-B，CLS
    "facebook-convnext-large",       # 对照组：CNN，已全局池化
]
READOUTS = ["cls", "patch_mean", "all_mean", "pooled"]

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
        print("=== selftest 未执行：未找到参考特征文件")
        print(f"    当前缓存目录：{common.config.vfm_feature_cache_dir_cls}")
        return 2
    print(f"=== selftest {'PASS' if ok else 'FAIL'}（{checked} 项）")
    return 0 if ok else 1


def run(models, datasets, out_path, batch_size):
    key = ["model", "dataset", "readout"]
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
                L = common.load(mk)
            except Exception as e:                                 # noqa: BLE001
                print(f"  [fail] {mk}: {type(e).__name__}: {e}")
                rows.append(dict(model=mk, dataset=ds, readout="load_error",
                                 note=f"{type(e).__name__}: {e}"))
                continue
            print(f"  {L}")

            # 无 CLS 的模型（Swin / CNN）只有池化向量，报 pooled 一行。
            # 有 CLS 的模型，pooled 与 all_mean 走的是同一句 t.mean(dim=1)，
            # 结果完全重复，所以这里只报三种真正的读出选择。
            avail = ["pooled"] if not L.has_cls else ["cls", "patch_mean", "all_mean"]
            for rd in avail:
                if (mk, ds, rd) in done:
                    print(f"    {rd:10s} 已有结果，跳过")
                    continue
                try:
                    X = common.extract(L, paths, batch_size, readout=rd)
                    r1, r3, h = common.pca_metrics(X)
                    m, sd = common.knn_top1(X, y)
                    rows.append(dict(model=mk, dataset=ds, readout=rd,
                                     R1=round(r1, 4), R3=round(r3, 4),
                                     H_var=round(h, 4),
                                     knn_top1=round(m * 100, 2),
                                     knn_std=round(sd * 100, 2),
                                     dim=int(X.shape[1]),
                                     n_images=int(X.shape[0]),
                                     n_prefix=L.n_prefix, note=""))
                    print(f"    {rd:10s} R1={r1:.3f} R3={r3:.3f} H={h:.3f} "
                          f"kNN={m * 100:.2f}±{sd * 100:.2f} dim={X.shape[1]}")
                except Exception as e:                             # noqa: BLE001
                    rows.append(dict(model=mk, dataset=ds, readout=rd,
                                     note=f"{type(e).__name__}: {e}"))
                    print(f"    {rd:10s} 失败: {e}")
            if not L.has_cls:
                print("    （该模型 token 序列无 CLS，读出固定为 pooled，"
                      "无非池化读出的可比项）")
            del L
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    common.write_csv(rows, out_path, key)


def main():
    ap = argparse.ArgumentParser(description="第 5 步：特征读出敏感性")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--dry-load", action="store_true")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="*", default=["AID", "HelloRS32"])
    ap.add_argument("--out", default=os.path.join(common.REPO, "revision_out",
                                                  "E_readout_sensitivity.csv"))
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
                L = common.load(mk)
                print(f"  OK   {L}")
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
