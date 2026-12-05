#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""C_check_metrics.py：第 3 步，把新特征算成论文口径的指标，并做确定性抽检

两件事
------
1. **指标体检**：对 `_repaired`（或 `--overwrite` 后的归档）逐 (model, dataset)
   算 R1 / R3 / H_var / k-NN，同时算归档旧值，并排给出位移。
   回传这一张表就够了，不必回传几十 GB 的特征文件。
2. **确定性 / 加载完整性抽检**（`--determinism`）：
(a) 同一模型连做两次前向，报最大绝对差，抓 drop_path、随机遮挡这类前向随机性；
(b) **重新加载模型再抽一次**，报最大绝对差，抓「权重根本没载入」。
   (b) 才是本次真正需要的检查：MTP 的 `init_weights()` 从不被调用时，
   (a) 完全正常（0.000000），只有 (b) 会暴露（实测 1.77）。
   原 D_determinism_check.py 只做了 (a)，且当时模型在 eval 下，
   于是得出「GFM/MTP 确定性」的错误结论。

用法
----
    python 01_extraction_audit/C_check_metrics.py                  # 只算指标
    python 01_extraction_audit/C_check_metrics.py --determinism    # 加抽检
    python 01_extraction_audit/C_check_metrics.py --feat-dir <路径>

输出
----
    revision_out/C_metrics_new.csv        新特征
    revision_out/C_metrics_archive.csv    归档旧特征（对照）
    revision_out/C_metrics_delta.csv      并排位移
    revision_out/C_determinism.csv        前向/重载抽检（--determinism）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common                                                       # noqa: E402

DEFAULT_MODELS = ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]
DEFAULT_DATASETS = ["AID", "HelloRS32", "UCMerced_LandUse", "MLRSNetDataset",
                    "Million_AID", "NWPU-RESISC45"]


def metrics_for(feat_dir, models, datasets, tag):
    rows = []
    for mk in models:
        for ds in datasets:
            fp = os.path.join(feat_dir, f"{mk}_{ds}_feat.npy")
            if not os.path.exists(fp):
                print(f"  [skip] 缺 {os.path.basename(fp)}")
                continue
            F = np.load(fp)
            if F.ndim > 2:
                F = F.reshape(F.shape[0], -1)
            y, cls = common.labels_only(ds)
            n = min(F.shape[0], y.size)
            if n == 0:
                print(f"  [skip] {mk} {ds}: 样本数 0")
                continue
            if F.shape[0] != y.size:
                print(f"  [warn] {mk} {ds}: 特征 {F.shape[0]} 行 vs 标签 {y.size}"
                      f"，取前 {n}")
            F, y = F[:n].astype(np.float32), y[:n]
            r1, r3, h = common.pca_metrics(F)
            acc, sd = common.knn_top1(F, y)
            Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-8)
            rows.append(dict(model=mk, dataset=ds, n=n, D=int(F.shape[1]),
                             n_class=len(cls),
                             R1=round(r1, 4), R3=round(r3, 4), H_var=round(h, 4),
                             knn=round(acc * 100, 2), knn_sd=round(sd * 100, 2),
                             meancos=round(common.mean_pairwise_cos(Fn), 4),
                             src=tag))
            print(f"  {mk:16s} {ds:18s} D={F.shape[1]:5d} R3={r3:.3f} "
                  f"H={h:.3f} kNN={acc * 100:5.1f}±{sd * 100:.1f}")
    return rows


def determinism_check(models, dataset, n_images):
    """两件事：

(a) **同模型两次前向**，抓前向里的随机性（drop_path、随机遮挡）。
(b) **重新加载后对比**，抓「权重根本没载入」。这一项才是关键：
        MTP 的 init_weights() 从不被调用时，(a) 完全正常（0.000000），
只有 (b) 才会暴露：实测同一进程重载两次，特征 max|Δ|=1.77。
    """
    print(f"\n=== 确定性抽检（{dataset}，前 {n_images} 张）")
    rows = []
    root = os.path.join(common.config.DATASET_DIR, dataset)
    paths, _, _ = common.list_images(root, n_images)

    for mk in models:
        rec = dict(model=mk)
        try:
            L = common.load(mk)
            rec["kind"] = L.kind
            d1 = common.determinism(L, paths) if paths else float("nan")
            f1 = common.extract(L, paths, batch_size=8)
            rec["forward_maxdiff"] = round(d1, 8)
            rec["forward_ok"] = bool(d1 <= 1e-6)
            del L
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            L2 = common.load(mk)
            f2 = common.extract(L2, paths, batch_size=8)
            del L2
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            d2 = float(np.abs(f1 - f2).max())
            rec["reload_maxdiff"] = round(d2, 8)
            rec["reload_ok"] = bool(d2 <= 1e-6)
        except Exception as e:                                     # noqa: BLE001
            print(f"  [fail] {mk}: {type(e).__name__}: {e}")
            rec.update(kind="?", forward_ok=False, reload_ok=False, note=str(e))
            rows.append(rec)
            continue

        tag = ("OK" if (rec["forward_ok"] and rec["reload_ok"]) else "SUSPECT")
        print(f"  {mk:32s} 前向 max|Δ|={rec['forward_maxdiff']:.6f}  "
              f"重载 max|Δ|={rec['reload_maxdiff']:.6f}  → {tag}")
        rows.append(rec)

    bad = [r for r in rows if not r.get("reload_ok", True)]
    if bad:
        print("\n  [WARN] 以下模型重新加载后特征改变，说明权重未真正载入或前向带随机性：")
        for r in bad:
            print(f"         {r['model']}  reload_max|Δ|={r.get('reload_maxdiff')}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="第 3 步：指标体检 + 确定性抽检")
    ap.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    ap.add_argument("--datasets", nargs="*", default=DEFAULT_DATASETS)
    ap.add_argument("--feat-dir", default=None,
                    help="新特征目录，默认 <缓存>_repaired")
    ap.add_argument("--determinism", action="store_true")
    ap.add_argument("--det-dataset", default="UCMerced_LandUse")
    ap.add_argument("--det-images", type=int, default=32)
    args = ap.parse_args()

    if not common.preflight():
        return 2

    arc = common.config.vfm_feature_cache_dir_cls
    new = args.feat_dir or (arc.rstrip("/\\") + "_repaired")
    print(f"新特征 {new}\n归档   {arc}\n")

    if not os.path.isdir(new):
        print(f"[FATAL] 新特征目录不存在：{new}")
        print("        先跑 B_reextract.py，或用 --feat-dir 指定 --overwrite 后的归档目录。")
        return 2

    print("=== 新特征")
    r_new = metrics_for(new, args.models, args.datasets, "new")
    print("\n=== 归档特征（对照）")
    r_arc = metrics_for(arc, args.models, args.datasets, "archive")

    out_dir = os.path.join(common.REPO, "revision_out")
    common.write_csv(r_new, os.path.join(out_dir, "C_metrics_new.csv"),
                     ["model", "dataset"])
    common.write_csv(r_arc, os.path.join(out_dir, "C_metrics_archive.csv"),
                     ["model", "dataset"])

    if r_new and r_arc:
        a = pd.DataFrame(r_arc)
        b = pd.DataFrame(r_new)
        j = b.merge(a, on=["model", "dataset"], suffixes=("_new", "_arc"))
        for c in ("R3", "H_var", "knn"):
            j[f"d_{c}"] = (j[f"{c}_new"] - j[f"{c}_arc"]).round(3)
        cols = ["model", "dataset", "R3_arc", "R3_new", "d_R3",
                "H_var_arc", "H_var_new", "d_H_var",
                "knn_arc", "knn_new", "d_knn"]
        print("\n=== 位移")
        print(j[cols].to_string(index=False))
        common.write_csv(j[cols].to_dict("records"),
                         os.path.join(out_dir, "C_metrics_delta.csv"),
                         ["model", "dataset"])

    if args.determinism:
        r_det = determinism_check(args.models, args.det_dataset, args.det_images)
        if r_det:
            common.write_csv(r_det, os.path.join(out_dir, "C_determinism.csv"),
                             ["model"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
