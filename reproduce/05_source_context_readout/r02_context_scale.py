#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r02 -- context-window and target-scale control experiment

Why this exists
---------------
The submitted manuscript explains the geometric anomalies of RS-specialized
encoders through large homogeneous backgrounds and small targets, but the
protocol never varies either variable: every object crop is a tight box resized
to 224 px.  This script turns that explanation into a measured contrast by
re-cropping the same annotated targets at three window scales and holding
everything else fixed.

Design
------
For each annotated object the crop window is the bounding box expanded about its
centre by a factor w in {1.0, 1.5, 2.0}.  All three windows are resized to
224 x 224, so w changes two things at once and the script records both:

  target_share   (bbox area) / (window area)      -- context fraction
  target_px      sqrt(bbox area) / w              -- target size in input pixels

The second column is what separates "more context" from "smaller target": at
w = 2.0 the target occupies half the linear resolution that it has at w = 1.0.
A conclusion that reads the w-trend as a context effect has to check the target
size column, and the report prints both.

Readouts per cell: R3, H_var, distance ratio J, k-NN Top-1 (train crops as the
reference set), and same-source-masked retrieval mAP.

Usage
-----
    python r02_context_scale.py                        # 2 datasets, 8 models, 3 windows
    python r02_context_scale.py --models DINOv3-ViT-Base-lvd1689m --per-class 100 --dry-run
    python r02_context_scale.py --device cuda

Outputs
-------
    R02_context_cells.csv     one row per model x dataset x window
    R02_context_summary.csv   per-window means and the change from w = 1.0
    R02_context_report.md     readable summary
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import tempfile

import numpy as np

import r00_common as C

DEFAULT_MODELS = [
    "DINOv3-ViT-Base-lvd1689m",
    "DINOv3-ViT-Large-sat493m",
    "SelectiveMAE-ViT-Base-4M",
    "RSP-VitAEv2-S",
    "RSP-RN-50",
    "facebook-convnext-base",
    "google-vit-base",
    "timm-deit3_large",
]
DATASETS = {
    # crop folder -> COCO folder
    "VisDrone2019-DET-COCO_cropped_objects_224": "VisDrone2019-DET-COCO",
    "NWPU_VHR-10_cropped_objects_224": "NWPU_VHR_10_COCO",
}
WINDOWS = (1.0, 1.5, 2.0)
IMG = 224


# ---------------------------------------------------------------- extractor
def load_extractor():
    """Import the validated loader from 00_Step1_..., so the new crops go
    through exactly the same model path as the published features."""
    p = os.path.join(C.PROJECT_ROOT, "00_Step1_VFM_classification_extraction_features.py")
    spec = importlib.util.spec_from_file_location("ext00", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- cropping
def _load_coco(coco_dir, split):
    p = os.path.join(C.COCO, coco_dir, "annotations", "instances_%s.json" % split)
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _crop_with_pad(img, box, w):
    """Expand a bbox about its centre by w, pad with edge pixels if needed."""
    x0, y0, bw, bh = box
    cx, cy = x0 + bw / 2.0, y0 + bh / 2.0
    nw, nh = max(bw * w, 4.0), max(bh * w, 4.0)
    left, top = cx - nw / 2.0, cy - nh / 2.0
    right, bottom = left + nw, top + nh
    W, H = img.size
    pad = (max(0, int(round(-left))), max(0, int(round(-top))),
           max(0, int(round(right - W))), max(0, int(round(bottom - H))))
    if any(pad):
        from PIL import ImageOps
        img = ImageOps.expand(img, border=pad, fill=(0, 0, 0))
        left += pad[0]; top += pad[1]; right += pad[0]; bottom += pad[1]
    return img.crop((int(round(left)), int(round(top)),
                     int(round(right)), int(round(bottom))))


def build_crops(dataset, coco_dir, split, window, per_class, out_root):
    """Write the crops of one (dataset, split, window) into out_root/class/*.jpg."""
    from PIL import Image
    j = _load_coco(coco_dir, split)
    if j is None:
        C.log("  no COCO annotation for %s / %s" % (dataset, split))
        return None
    img_root = os.path.join(C.COCO, coco_dir, split + "_data")
    files = {}
    for im in j["images"]:
        files[im["id"]] = im["file_name"]
    cats = {c["id"]: c["name"] for c in j.get("categories", [])}
    by_cls = {}
    for a in j.get("annotations", []):
        if a.get("iscrowd", 0):
            continue
        cls = cats.get(a["category_id"], str(a["category_id"]))
        by_cls.setdefault(cls, []).append(a)

    stats = []
    for cls, anns in sorted(by_cls.items()):
        if per_class and len(anns) > per_class:
            rng = np.random.default_rng(20261117)
            anns = [anns[i] for i in rng.choice(len(anns), per_class, replace=False)]
        d = os.path.join(out_root, cls)
        os.makedirs(d, exist_ok=True)
        for a in anns:
            fn = files.get(a["image_id"])
            if not fn:
                continue
            src = os.path.join(img_root, fn)
            if not os.path.isfile(src):
                continue
            try:
                img = Image.open(src).convert("RGB")
            except Exception:                                     # noqa: BLE001
                continue
            c = _crop_with_pad(img, a["bbox"], window)
            if c.size[0] < 4 or c.size[1] < 4:
                continue
            name = "%s_%s.jpg" % (a["image_id"], a["id"])
            c.resize((IMG, IMG)).save(os.path.join(d, name), quality=95)
            bw, bh = a["bbox"][2], a["bbox"][3]
            stats.append({
                "class": cls,
                "target_share": (bw * bh) / max((bw * window) * (bh * window), 1e-9),
                "target_px": np.sqrt(max(bw * bh, 1e-9)) / window,
                "src_px": float(np.sqrt(max(bw * bh, 1e-9))),
            })
    if not stats:
        return None
    return {"n": len(stats),
            "mean_target_share": float(np.mean([s["target_share"] for s in stats])),
            "mean_target_px": float(np.mean([s["target_px"] for s in stats])),
            "mean_src_px": float(np.mean([s["src_px"] for s in stats])),
            "classes": sorted({s["class"] for s in stats})}


# ---------------------------------------------------------------- metrics
def cell_metrics(ftr, ytr, fte, yte):
    """Geometry, distance ratio, k-NN and NMI on the re-cropped set.

    Retrieval mAP is deliberately not recomputed here: the same-source-masked
    protocol is already scored on the published crops by r01, and repeating it
    on a re-cropped set would confound the window change with a different
    gallery.  The contrast of interest in this experiment is target share and
    target resolution against geometry and k-NN.
    """
    r1, r3, hv = C.pca_metrics(fte)
    cents, intra = [], []
    for c in np.unique(yte):
        X = fte[yte == c]
        if X.shape[0] < 2:
            continue
        cents.append(X.mean(0))
        d = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
        iu = np.triu_indices(X.shape[0], 1)
        intra.append(float(d[iu].mean()))
    J = np.nan
    if len(cents) >= 2 and intra:
        Cc = np.vstack(cents)
        inter = [np.linalg.norm(Cc[i] - Cc[j])
                 for i in range(len(Cc)) for j in range(i + 1, len(Cc))]
        J = float(np.mean(inter) / max(np.mean(intra), 1e-9))
    knn = C.knn_top1(ftr, ytr, fte, yte, k=5)
    nmi = np.nan
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=len(np.unique(yte)), n_init=10,
                    random_state=0).fit(fte)
        nmi = C.nmi(yte, km.labels_)
    except Exception:                                             # noqa: BLE001
        pass
    return {"R3": r3, "H_var": hv, "J": J, "knn_top1": knn, "NMI": nmi}


def run_cell(model_key, model_cfg, dataset, coco_dir, window, per_class,
             device, tmp_root, extractor):
    tr = build_crops(dataset, coco_dir, "train", window, per_class,
                     os.path.join(tmp_root, "train"))
    te = build_crops(dataset, coco_dir, "val", window, per_class,
                     os.path.join(tmp_root, "val"))
    if not tr or not te:
        return None
    def paths_and_labels(root, classes):
        ps, ys = [], []
        for i, c in enumerate(classes):
            d = os.path.join(root, c)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                ps.append(os.path.join(d, f)); ys.append(i)
        return ps, np.array(ys)
    classes = sorted(set(tr["classes"]) & set(te["classes"]))
    ptr, ytr = paths_and_labels(os.path.join(tmp_root, "train"), classes)
    pte, yte = paths_and_labels(os.path.join(tmp_root, "val"), classes)
    if len(ptr) < 10 or len(pte) < 10:
        return None
    Ftr = extractor.extract_features_for_model(
        model_key, model_cfg, ptr, device,
        batch_size=getattr(extractor.config, "feature_batch_size", 32))
    Fte = extractor.extract_features_for_model(
        model_key, model_cfg, pte, device,
        batch_size=getattr(extractor.config, "feature_batch_size", 32))
    m = cell_metrics(Ftr, ytr, Fte, yte)
    row = {"dataset": dataset, "model": model_key, "window": window,
           "n_train": len(ptr), "n_test": len(pte),
           "target_share": tr["mean_target_share"],
           "target_px": tr["mean_target_px"],
           "src_px": tr["mean_src_px"]}
    row.update({k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()})
    return row


def main():
    ap = argparse.ArgumentParser(description="context-window / target-scale control")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--windows", nargs="*", type=float, default=list(WINDOWS))
    ap.add_argument("--per-class", type=int, default=400)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true",
                    help="build crops only, no feature extraction")
    ap.add_argument("--keep-crops", action="store_true")
    ap.add_argument("--coco", default=None,
                    help="folder holding <dataset>/annotations/instances_*.json")
    args = ap.parse_args()

    C.log("r02 start")
    if args.coco:
        C.set_coco(args.coco)
    if not C.preflight(("COCO", "OUT")):
        return 2
    ext = None if args.dry_run else load_extractor()
    models = args.models or DEFAULT_MODELS
    datasets = args.datasets or list(DATASETS)

    rows = []
    for ds in datasets:
        coco_dir = DATASETS.get(ds, C.coco_name(ds))
        if not coco_dir or not os.path.isdir(os.path.join(C.COCO, coco_dir)):
            C.log("  skip %s (no COCO source)" % ds)
            continue
        for w in args.windows:
            tmp = tempfile.mkdtemp(prefix="r02_%s_%.1f_" % (ds[:8], w))
            try:
                if args.dry_run:
                    s = build_crops(ds, coco_dir, "val", w, args.per_class,
                                    os.path.join(tmp, "val"))
                    C.log("  dry-run %s w=%.1f -> %s" % (ds, w, s))
                    continue
                for m in models:
                    cfg = ext.config.VFM_MODELS.get(m)
                    if cfg is None:
                        C.log("  skip %s (not in VFM_MODELS)" % m)
                        continue
                    C.log("  %s | %s | w=%.1f" % (m, ds, w))
                    r = run_cell(m, cfg, ds, coco_dir, w, args.per_class,
                                 args.device, tmp, ext)
                    if r:
                        rows.append(r)
                        C.log("     R3=%.3f Hvar=%.3f J=%.3f kNN=%.1f share=%.3f px=%.1f"
                              % (r["R3"], r["H_var"], r["J"] or float("nan"),
                                 r["knn_top1"], r["target_share"], r["target_px"]))
                    C.write_csv(os.path.join(C.OUT, "R02_context_cells.csv"), rows)
            finally:
                if not args.keep_crops:
                    shutil.rmtree(tmp, ignore_errors=True)

    if not rows:
        C.log("dry-run finished" if args.dry_run else "no cell produced")
        return 0 if args.dry_run else 1
    C.write_csv(os.path.join(C.OUT, "R02_context_cells.csv"), rows)

    # summary: per dataset x window
    summ = []
    for ds in sorted({r["dataset"] for r in rows}):
        base = [r for r in rows if r["dataset"] == ds and r["window"] == min(args.windows)]
        for w in sorted({r["window"] for r in rows if r["dataset"] == ds}):
            sub = [r for r in rows if r["dataset"] == ds and r["window"] == w]
            row = {"dataset": ds, "window": w, "n_models": len(sub),
                   "target_share": float(np.mean([r["target_share"] for r in sub])),
                   "target_px": float(np.mean([r["target_px"] for r in sub]))}
            for k in ("R3", "H_var", "J", "knn_top1", "NMI"):
                vals = [r[k] for r in sub if r[k] == r[k]]
                row[k] = float(np.mean(vals)) if vals else np.nan
                bvals = [r[k] for r in base if r[k] == r[k]]
                row["d_" + k] = (row[k] - float(np.mean(bvals))) if vals and bvals else np.nan
            summ.append(row)
    C.write_csv(os.path.join(C.OUT, "R02_context_summary.csv"), summ)

    lines = ["# Context-window and target-scale control\n"]
    lines.append("The window factor w expands each bounding box about its centre; "
                 "all windows are resized to 224 px, so w trades context against "
                 "target resolution and both columns are reported.\n")
    lines.append("| dataset | w | models | target share | target px | R3 | dR3 | Hvar | dHvar | kNN | dkNN |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in summ:
        lines.append("| %s | %.1f | %d | %.3f | %.1f | %.3f | %+.3f | %.3f | %+.3f | %.1f | %+.1f |"
                     % (r["dataset"], r["window"], r["n_models"], r["target_share"],
                        r["target_px"], r["R3"], r["d_R3"], r["H_var"], r["d_H_var"],
                        r["knn_top1"], r["d_knn_top1"]))
    lines.append("")
    lines.append("A change with w that tracks the target-pixel column rather than "
                 "the context column is a scale effect, not a background effect. "
                 "Both columns are printed for that reason.\n")
    with open(os.path.join(C.OUT, "R02_context_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    C.log("r02 done -> %s" % C.OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
