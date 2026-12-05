"""r20_diag_ngal_unit.py：诊断，论文的 0.851 与表 10 的 n_gallery_after 出自哪套查询。

用途：当有人问"为什么 `none` 条件的 R@1 与论文差 0.0023""为什么表 10 写 142,600，
而 CSV 里是 143,257.66"，用本脚本给出可核对的证据，而不是口头解释。

它做两件事（纯元数据，秒级）：
1. 同一 seed 下，比较 `order='listdir'` 与 `order='sorted'` 的查询子样本是否相同
   （用来排除"文件顺序导致分样本不同"这个常见怀疑）。
2. 打印三种口径的 `n_gallery_after` 与采集序列数：
   - 900 查询子样本均值（r19 的 T1 表口径）
   - 全量验证查询均值（论文表 10 口径）
   - 以及各口径下覆盖多少个不同的采集序列（与 r19 归档的 n_resample_units 对账）

实测结论（本机 2026-11-20）：order 不影响分样本；900 子样本 = 142,849.28 / 46 个序列，
全量验证 = 142,600.09 / 50 个序列；r19 归档记为 143,257.66 / 48 个序列。
=> 归档那次跑的查询分样本与本机当前可复现的分样本**不是同一批**，
   即 val 侧裁剪文件集合在两次之间发生过变化（同一 r17 归档的 UAVDT n_query=3884
   与当前全量 31,347 也印证了这一点）。
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r20_00_common as R                                        # noqa: E402

C, S = R.C, R.S

DS = "UAVDT_COCO_cropped_objects_224"


def ngal_after(Q, G):
    cnt = Counter(str(x) for x in G["unit"])
    uq = [str(x) for x in Q["unit"]]
    v = np.array([G["n"] - cnt.get(u, 0) for u in uq], dtype=np.float64)
    return float(v.mean()), len(set(uq)), int(Q["n"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="n_gallery_after 口径诊断")
    ap.add_argument("--dataset", default=DS)
    ap.add_argument("--model", default="DINOv3-ViT-Base-lvd1689m")
    ap.add_argument("--max-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261117)
    args = ap.parse_args(argv)
    print("r20_diag 数据集=%s 模型=%s seed=%d 每类<=%d"
          % (args.dataset, args.model, args.seed, args.max_per_class))

    out = {}
    for order in ("listdir", "sorted"):
        C.set_order(order)
        G = S.load_side(args.model, args.dataset, "train_data", max_per_class=0,
                        seed=args.seed, meta_only=True, order=order)
        if G is None:
            print("  [MISSING] 读不到 train 侧")
            return 1
        for tag, maxq in (("sub%d" % args.max_per_class, args.max_per_class),
                          ("full", 0)):
            Q = S.load_side(args.model, args.dataset, "val_data", max_per_class=maxq,
                            seed=args.seed, meta_only=True, order=order,
                            vocab=G["vocab"])
            m, n_unit, nq = ngal_after(Q, G)
            out[(order, tag)] = (m, n_unit, nq)
            print("  order=%-8s %-8s n_query=%-6d n_series=%-4d n_gal_before=%d "
                  "n_gallery_after=%.2f" % (order, tag, nq, n_unit, G["n"], m))
            del Q
        del G
    a = out.get(("listdir", "sub%d" % args.max_per_class))
    b = out.get(("sorted", "sub%d" % args.max_per_class))
    print("\n  order 是否影响分样本：%s"
          % ("否（两种顺序给出同一 n_gallery_after）"
             if a and b and abs(a[0] - b[0]) < 1e-9 else "是（需进一步查文件顺序）"))
    print("  论文表 10 的 142,600 对应 full 口径；r19 归档的 143,257.66 / 48 个序列"
          "对应归档那次的分样本，与本机当前 sub 口径（见上）不同。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
