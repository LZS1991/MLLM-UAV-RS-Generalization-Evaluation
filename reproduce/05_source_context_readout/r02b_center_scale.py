#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r02b -- context versus scale, without the original detection images

Why a substitute is needed
--------------------------
`r02_context_scale.py` expands each bounding box in the original detection image
and therefore needs that image.  The machine that runs the heavy jobs has only
the 224 px crops, so the window cannot be widened there.  This script works the
other way round: it takes the existing tight crop and degrades it in controlled
ways, which separates the two factors that the widening experiment confounds.

Four conditions from one crop
-----------------------------
  base      the crop as published, resized to 224
  tight     centre 50 per cent, upscaled back to 224
            -> the target occupies twice the linear extent, fewer background
               pixels are visible
  shrink    the whole crop downscaled to 50 per cent, zero-padded back to 224
            -> the target occupies half the linear extent, the surrounding area
               is black rather than imaged
  shrink_edge
            the whole crop downscaled to 50 per cent, padded by replicating the
            border back to 224
            -> same target size as `shrink`, but the padding is an extrapolation
               of the crop's own edge instead of black

What the contrast identifies
----------------------------
`tight` against `base` moves target share and resolution together, in the
direction of less context.  `shrink` against `base` moves the same two
quantities in the opposite direction but removes real content from the border.
`shrink_edge` against `shrink` holds the target size and share fixed and varies
only what the border contains: black or an extrapolation of the crop.  A metric
that moves between `shrink` and `shrink_edge` is sensitive to context content; a
metric that moves between `base` and `tight` or between `base` and `shrink` is
sensitive to target share or resolution.  The two are reported side by side.

What it cannot do
-----------------
It cannot widen the window, because the pixels outside the published crop were
never stored.  A true `w > 1` experiment still needs the original detections;
this script bounds how much of the published geometry can plausibly be a
target-share artefact, and it does so on the machine that has the crops.

Usage
-----
    python r02b_center_scale.py --dry-run                 # build the variants only
    python r02b_center_scale.py --device cuda --per-class 100
    python r02b_center_scale.py --models DINOv3-ViT-Base-lvd1689m --per-class 30

Outputs
-------
    R02b_cells.csv      per model x dataset x condition
    R02b_summary.csv    per dataset x condition, with the deltas that matter
    R02b_report.md      readable summary
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import tempfile

import numpy as np

import r00_common as C

# one or two per Paradigm x Domain group, so that the group ordering can be
# re-derived under each condition instead of only the pooled mean
DEFAULT_MODELS = [
    "DINOv3-ViT-Base-lvd1689m",        # SS-Disc(N)
    "DINOv3-ViT-Large-lvd1689m",       # SS-Disc(N)
    "DINOv3-ViT-Large-sat493m",        # SS-Disc(RS)
    "RSP-VitAEv2-S",                   # SS-Disc(RS)
    "RSP-RN-50",                       # SS-Disc(RS)
    "SelectiveMAE-ViT-Base-4M",        # MIM(RS)
    "facebook-vit-mae-large",          # MIM(N)
    "microsoft-beit-large",            # MIM(N)
    "GFM_SwinB",                       # MIM(RS-GFM)
    "google-vit-base",                 # Sup(N)
    "facebook-convnext-base",          # Sup(N)
    "Sentinel2_SwinB_MI_RGB",          # Sup(RS)
    "Aerial_SwinB_MI",                 # Sup(Aer)
]
DATASETS = [
    "VisDrone2019-DET-COCO_cropped_objects_224",
    "NWPU_VHR-10_cropped_objects_224",
]
CONDS = ("base", "tight", "shrink", "shrink_edge")
IMG = 224


def _read_csv(path):
    import csv as _csv
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(_csv.DictReader(f))


def load_extractor():
    p = os.path.join(C.PROJECT_ROOT, "00_Step1_VFM_classification_extraction_features.py")
    spec = importlib.util.spec_from_file_location("ext00", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _split_dir(dataset, split):
    """Crop folders are organised as <dataset>/<split>/<class>/*.jpg."""
    d = os.path.join(C.DATA, dataset, split)
    return d if os.path.isdir(d) else ""


def build_variants(dataset, per_class, out_root, split="val_data"):
    """Write the four conditions of one dataset into out_root/<cond>/<class>/."""
    from PIL import Image, ImageOps
    src = _split_dir(dataset, split)
    if not src:
        src = _split_dir(dataset, "train_data")
        if not src:
            C.log("  %s not found (no val_data or train_data)" % dataset)
            return None
        split = "train_data"
    classes = sorted(d for d in os.listdir(src)
                     if os.path.isdir(os.path.join(src, d)))
    rng = np.random.default_rng(20261117)
    n_total = 0
    for c in classes:
        d = os.path.join(src, c)
        fs = sorted(f for f in os.listdir(d)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif")))
        if per_class and len(fs) > per_class:
            fs = [fs[j] for j in rng.choice(len(fs), per_class, replace=False)]
        for f in fs:
            try:
                img = Image.open(os.path.join(d, f)).convert("RGB")
            except Exception:                                     # noqa: BLE001
                continue
            if img.size != (IMG, IMG):
                img = img.resize((IMG, IMG))
            for cond in CONDS:
                if cond == "base":
                    out = img
                elif cond == "tight":
                    m = IMG // 4
                    out = img.crop((m, m, IMG - m, IMG - m)).resize((IMG, IMG))
                elif cond == "shrink":
                    h = IMG // 2
                    small = np.asarray(img.resize((h, h)))
                    pad = (IMG - h) // 2
                    canvas = np.zeros((IMG, IMG, 3), dtype=small.dtype)
                    canvas[pad:pad + h, pad:pad + h] = small
                    out = Image.fromarray(canvas)
                else:                                             # shrink_edge
                    h = IMG // 2
                    small = np.asarray(img.resize((h, h)))
                    pad = (IMG - h) // 2
                    canvas = np.pad(small, ((pad, pad), (pad, pad), (0, 0)),
                                    mode="edge")
                    out = Image.fromarray(canvas.astype(np.uint8))
                dd = os.path.join(out_root, cond, c)
                os.makedirs(dd, exist_ok=True)
                out.save(os.path.join(dd, f), quality=95)
            n_total += 1
    return {"n": n_total, "classes": classes, "split": split}


def _paths(root, classes):
    ps, ys = [], []
    for i, c in enumerate(classes):
        d = os.path.join(root, c)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            ps.append(os.path.join(d, f))
            ys.append(i)
    return ps, np.array(ys)


def _metrics(F, y):
    r1, r3, hv = C.pca_metrics(F)
    rng = np.random.default_rng(20261117)
    idx = rng.permutation(len(y))
    cut = int(0.7 * len(y))
    knn = C.knn_top1(F[idx[:cut]], y[idx[:cut]], F[idx[cut:]], y[idx[cut:]], k=5)
    nmi = np.nan
    try:
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=len(np.unique(y)), n_init=10, random_state=0).fit(F)
        nmi = C.nmi(y, km.labels_)
    except Exception:                                             # noqa: BLE001
        pass
    return {"R3": r3, "H_var": hv, "knn_top1": knn, "NMI": nmi}


def run(args, ext):
    rows = []
    skipped = []
    for ds in args.datasets:
        tmp = tempfile.mkdtemp(prefix="r02b_")
        try:
            info = build_variants(ds, args.per_class, tmp, args.split)
            if not info:
                continue
            C.log("  %s [%s]: %d crops, %d classes, 4 conditions"
                  % (ds, info["split"], info["n"], len(info["classes"])))
            if args.dry_run:
                for c in CONDS:
                    k = len(_paths(os.path.join(tmp, c), info["classes"])[0])
                    C.log("    %-12s %d files" % (c, k))
                continue
            # one ordered list over all four conditions, so each checkpoint is
            # loaded once instead of once per condition
            classes = info["classes"]
            order, labels, spans = [], [], {}
            for cond in CONDS:
                for ci, c in enumerate(classes):
                    d = os.path.join(tmp, cond, c)
                    if not os.path.isdir(d):
                        continue
                    fs = sorted(f for f in os.listdir(d)
                                if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif")))
                    spans[(cond, ci)] = (len(order), len(order) + len(fs))
                    order += [os.path.join(d, f) for f in fs]
                    labels += [ci] * len(fs)
            labels = np.array(labels)
            C.log("  %s: %d crops across four conditions, one pass per model"
                  % (ds, len(order)))

            for mk in args.models:
                cfg = ext.config.VFM_MODELS.get(mk)
                if cfg is None:
                    C.log("  skip %s (not in VFM_MODELS)" % mk)
                    continue
                try:
                    F = ext.extract_features_for_model(
                        mk, cfg, order, args.device,
                        batch_size=getattr(ext.config, "feature_batch_size", 32))
                except Exception as e:                            # noqa: BLE001
                    C.log("  SKIP %s: cannot load or run (%s: %s)"
                          % (mk, type(e).__name__, str(e)[:160]))
                    skipped.append({"dataset": ds, "model": mk,
                                    "reason": "%s: %s" % (type(e).__name__, str(e)[:160])})
                    C.write_csv(os.path.join(C.OUT, "R02b_skipped.csv"), skipped)
                    continue
                F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
                for cond in CONDS:
                    idx = np.concatenate([np.arange(a, b) for (cc, _ci), (a, b)
                                          in spans.items() if cc == cond]) \
                        if any(cc == cond for (cc, _ci) in spans) else np.array([], int)
                    if idx.size < 20:
                        continue
                    m = _metrics(F[idx], labels[idx])
                    row = {"dataset": ds, "model": mk, "condition": cond,
                           "n_images": int(idx.size)}
                    row.update({k: (round(v, 6) if isinstance(v, float) else v)
                                for k, v in m.items()})
                    rows.append(row)
                    C.log("    %-28s %-12s R3=%.3f Hvar=%.3f kNN=%.1f"
                          % (mk, cond, m["R3"], m["H_var"], m["knn_top1"]))
                    C.write_csv(os.path.join(C.OUT, "R02b_cells.csv"), rows)
        finally:
            if not args.keep:
                shutil.rmtree(tmp, ignore_errors=True)
    return rows


def summarise(rows):
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        base = [r for r in rows if r["dataset"] == ds and r["condition"] == "base"]
        for cond in CONDS:
            sub = [r for r in rows if r["dataset"] == ds and r["condition"] == cond]
            if not sub:
                continue
            rec = {"dataset": ds, "condition": cond, "n_models": len(sub)}
            for k in ("R3", "H_var", "knn_top1", "NMI"):
                vals = [r[k] for r in sub if r[k] == r[k]]
                rec[k] = float(np.mean(vals)) if vals else np.nan
                bvals = [r[k] for r in base if r[k] == r[k]]
                rec["d_" + k] = (rec[k] - float(np.mean(bvals))) if vals and bvals else np.nan
            out.append(rec)
    return out


def group_summary(rows):
    """Group means per condition, plus the ordering each condition produces.

    The point of the experiment is not the size of the shift but whether the
    ordering of the paradigms survives a change of the crop window.  This
    function reports both, and flags any pair of groups that swaps.
    """
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        for cond in CONDS:
            sub = [r for r in rows if r["dataset"] == ds and r["condition"] == cond]
            if not sub:
                continue
            for g in sorted({C.GROUP.get(r["model"], "?") for r in sub}):
                ss = [r for r in sub if C.GROUP.get(r["model"], "?") == g]
                rec = {"dataset": ds, "condition": cond, "group": g,
                       "n_models": len(ss)}
                for k in ("R3", "H_var", "knn_top1"):
                    vals = [r[k] for r in ss if r[k] == r[k]]
                    rec[k] = float(np.mean(vals)) if vals else np.nan
                out.append(rec)
    return out


def ordering_change(gs):
    """For each dataset, compare the group order under base with each condition."""
    lines = []
    for ds in sorted({r["dataset"] for r in gs}):
        orders = {}
        for cond in CONDS:
            sub = [r for r in gs if r["dataset"] == ds and r["condition"] == cond]
            if not sub:
                continue
            order = [r["group"] for r in sorted(sub, key=lambda x: (-x["R3"], x["group"]))]
            orders[cond] = order
        if "base" not in orders:
            continue
        ref = orders["base"]
        for cond, order in orders.items():
            if cond == "base":
                continue
            # every ordered pair of the reference, checked against this condition
            moved = []
            for i in range(len(ref)):
                for j in range(i + 1, len(ref)):
                    a, b = ref[i], ref[j]
                    if a in order and b in order and order.index(a) > order.index(b):
                        moved.append((a, b))
            lines.append({"dataset": ds, "condition": cond,
                          "same_order": order == ref,
                          "n_inversions": len(moved),
                          "swapped": ";".join("%s/%s" % p for p in moved)})
    return lines


def main():
    ap = argparse.ArgumentParser(description="context versus scale from the crops alone")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--split", default="val_data",
                    help="val_data (default) or train_data; val_data is the "
                         "evaluation split of the retrieval protocol")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild the summary tables and the report from "
                         "R02b_cells.csv, without touching a model")
    args = ap.parse_args()
    args.models = args.models or DEFAULT_MODELS
    args.datasets = args.datasets or DATASETS

    C.log("r02b start")
    if not C.preflight(("DATA", "OUT")):
        return 2
    if args.report_only:
        return report_only()
    ext = None if args.dry_run else load_extractor()
    rows = run(args, ext)
    if not rows:
        C.log("dry-run finished" if args.dry_run else "no cell produced")
        return 0 if args.dry_run else 1

    write_outputs(rows)
    C.log("r02b done -> %s" % C.OUT)
    return 0


def _num(v):
    try:
        f = float(v)
        return int(f) if abs(f - round(f)) < 1e-9 else f
    except Exception:                                             # noqa: BLE001
        return v


def report_only():
    """Rebuild everything downstream of the cell table, without a model."""
    C.log("r02b report-only")
    path = os.path.join(C.OUT, "R02b_cells.csv")
    if not os.path.isfile(path):
        C.log("  R02b_cells.csv not found; run the extraction first")
        return 2
    rows = [{k: _num(v) for k, v in r.items()} for r in _read_csv(path)]
    write_outputs(rows)
    C.log("r02b done -> %s" % C.OUT)
    return 0


def write_outputs(rows):
    C.write_csv(os.path.join(C.OUT, "R02b_cells.csv"), rows)
    summ = summarise(rows)
    C.write_csv(os.path.join(C.OUT, "R02b_summary.csv"), summ)
    gs = group_summary(rows)
    C.write_csv(os.path.join(C.OUT, "R02b_groups.csv"), gs)
    oc = ordering_change(gs)
    C.write_csv(os.path.join(C.OUT, "R02b_ordering.csv"), oc)

    lines = ["# Context versus scale, measured on the crops alone\n"]
    lines.append("`tight` doubles the linear size of the target; `shrink` halves it "
                 "and fills the border with black; `shrink_edge` keeps the target "
                 "size of `shrink` and fills the border by replicating the crop "
                 "border. Reading `shrink_edge - shrink` isolates context content "
                 "at fixed target size, while `tight - base` and `shrink - base` "
                 "move target share and resolution together.\n")
    lines.append("| dataset | condition | models | R3 | dR3 | Hvar | dHvar | kNN | dkNN |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in summ:
        lines.append("| %s | %s | %d | %.4f | %+.4f | %.4f | %+.4f | %.2f | %+.2f |"
                     % (r["dataset"], r["condition"], r["n_models"], r["R3"],
                        r["d_R3"], r["H_var"], r["d_H_var"], r["knn_top1"],
                        r["d_knn_top1"]))
    lines.append("")
    lines.append("A large `shrink_edge - shrink` means the metric follows what the "
                 "border contains rather than how much of the image the target "
                 "occupies, and the background explanation in the Discussion would "
                 "then have support. A near-zero value there, with the deltas "
                 "concentrated in `tight` and `shrink`, means the metric follows "
                 "target share and resolution instead.\n")
    if gs:
        lines.append("## Group ordering under each condition\n")
        lines.append("| dataset | condition | group order by R3 |")
        lines.append("|---|---|---|")
        for ds in sorted({r["dataset"] for r in gs}):
            for cond in CONDS:
                sub = [r for r in gs if r["dataset"] == ds and r["condition"] == cond]
                if not sub:
                    continue
                order = [r["group"] for r in sorted(sub, key=lambda x: (-x["R3"], x["group"]))]
                lines.append("| %s | %s | %s |" % (ds, cond, " > ".join(order)))
        lines.append("")
    if oc:
        lines.append("## Does the ordering survive the crop change?\n")
        lines.append("| dataset | condition | same as base | inversions | swapped pairs |")
        lines.append("|---|---|---|---|---|")
        for r in oc:
            lines.append("| %s | %s | %s | %d | %s |"
                         % (r["dataset"], r["condition"],
                            "yes" if r["same_order"] else "no",
                            r["n_inversions"], r["swapped"] or "-"))
        lines.append("")
        lines.append("An ordering that holds across all four conditions means the "
                     "group comparison does not depend on the crop window; one that "
                     "does not means the window has to be stated whenever the "
                     "ordering is reported.\n")
    with open(os.path.join(C.OUT, "R02b_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    if os.path.isfile(os.path.join(C.OUT, "R02b_skipped.csv")):
        lines.append("")
        lines.append("## Checkpoints skipped\n")
        lines.append("These could not be loaded, usually because the weight file is "
                     "absent on this machine, so the groups they represent are "
                     "missing from the ordering test. See `R02b_skipped.csv`.\n")
        for r in _read_csv(os.path.join(C.OUT, "R02b_skipped.csv")):
            lines.append("- %s (%s): %s" % (r["model"], r["dataset"], r["reason"]))
        with open(os.path.join(C.OUT, "R02b_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
