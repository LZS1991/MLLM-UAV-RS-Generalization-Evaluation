#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""export_coco_index.py -- 从原始 COCO 标注导出精简索引

为什么需要它
------------
r01 判断「两张裁剪是否来自同一张源图」只需 COCO 标注里的 ``images`` 数组
（id 与 file_name）。原始 ``instances_*.json`` 里 ``annotations`` 占九成以上体积，
而跑 r01 的机器往往没有那批原始检测大图，也不需要它们。

本脚本把这部分抽出来，每个数据集每个 split 写一个小文件，
放到 ``<out>/coco_index/<dataset>/annotations/instances_<split>_images.json``。
把它整个目录拷到目标机器，``r00_common.coco_image_map`` 会自动识别这种精简格式，
r01 的 source / series 两种口径即可正常工作。

注意：r02 需要原图做重新裁剪，本脚本**不能**替代原图，只解决 r01。

用法
----
    python export_coco_index.py                  # 用 r00 探测到的 COCO 根
    python export_coco_index.py --coco G:/.../OriginData_COCO_format
    python export_coco_index.py --out D:/coco_index
"""
from __future__ import annotations

import argparse
import json
import os

import r00_common as C

DATASETS = [
    "VisDrone2019-DET-COCO",
    "UAVDT_COCO",
    "NWPU_VHR_10_COCO",
    "RSOD-COCO",
    "TGRS-HRRSD",
]
SPLITS = ("train", "val", "dev")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    args = ap.parse_args()

    if args.coco:
        C.set_coco(args.coco)
    root = C.COCO
    if not root or not os.path.isdir(root):
        C.log("COCO root not found.  Pass --coco.")
        return 2
    out_root = args.out or os.path.join(C.OUT, "coco_index")
    C.log("source %s\n  -> %s" % (root, out_root))

    total = 0
    for ds in (args.datasets or DATASETS):
        src_dir = os.path.join(root, ds, "annotations")
        if not os.path.isdir(src_dir):
            C.log("  skip %s (no annotations folder)" % ds)
            continue
        for sp in SPLITS:
            p = os.path.join(src_dir, "instances_%s.json" % sp)
            if not os.path.isfile(p):
                continue
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
            imgs = [{"id": im["id"], "file_name": im.get("file_name", "")}
                    for im in j.get("images", [])]
            if not imgs:
                C.log("  %-22s %-5s images=0, skipped" % (ds, sp))
                continue
            d = os.path.join(out_root, ds, "annotations")
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, "instances_%s_images.json" % sp)
            with open(dst, "w", encoding="utf-8") as f:
                json.dump({"images": imgs}, f)
            size = os.path.getsize(dst)
            total += size
            C.log("  %-22s %-5s images=%5d  %6.1f KB"
                  % (ds, sp, len(imgs), size / 1024.0))

    if not total:
        C.log("nothing exported")
        return 1
    C.log("\ntotal %.2f MB.  Copy this folder to the target machine and run\n"
          "  python r01_source_masked_retrieval.py --audit-only --coco <copied>/coco_index"
          % (total / 1048576.0))
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
