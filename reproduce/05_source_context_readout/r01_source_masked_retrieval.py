#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r01 -- retrieval rescoring with same-source and same-series gallery masking

What this answers
-----------------
The submitted protocol takes gallery instances from the train split and query
instances from the validation split supplied with each detection dataset.  Crop
file names carry ``<source_image_id>_<object_id>.jpg``, so the share of queries
that have a same-source instance in the gallery is measurable and, for the UAV
sets, large.  This script recomputes Recall@k and mAP under three conditions:

  none      the submitted protocol, no masking
  source    gallery instances sharing the query's source image are removed
  series    gallery instances sharing the query's acquisition series are removed
            (UAV sets only; VisDrone frames ``0000002_00005_d_0000014`` and UAVDT
            frames ``M0101_000005`` carry the sequence in the first block)

For every condition the class-frequency-matched chance level is recomputed on
the *effective* gallery of each query, so a masked score is still read against
the right floor.  Scoring uses the exact expression for E[Recall@k] and
E[AP] = (n+1)/(N+1) for a uniformly random ranking, which is cheaper and has no
sampling error relative to the 400-draw estimate used in S13.6.

Only the 29 checkpoints with valid object-crop features are scored by default;
the three defective ones are refused, and the refusal is written to the report.

Usage
-----
    python r01_source_masked_retrieval.py                  # all 29 x 6, full queries
    python r01_source_masked_retrieval.py --quick          # 15 representatives, 300 q/class
    python r01_source_masked_retrieval.py --device cuda --resume
    python r01_source_masked_retrieval.py --datasets VisDrone2019-DET-COCO_cropped_objects_224

Outputs (in $R17_OUT)
---------------------
    R01_retrieval_conditions.csv   one row per model x dataset x condition
    R01_group_summary.csv          group means of the three conditions
    R01_baseline.csv               chance level on the effective gallery
    R01_source_audit.csv           source and series counts per dataset
    R01_report.md                  readable summary with the gate table
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import r00_common as C

try:
    import torch
    HAS_TORCH = True
except Exception:                                                 # noqa: BLE001
    HAS_TORCH = False

QUICK_MODELS = [
    "DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-sat493m",
    "RSP-VitAEv2-S", "RSP-RN-50",
    "SelectiveMAE-ViT-Base-4M", "facebook-vit-mae-base", "microsoft-beit-large",
    "timm-eva02-large",
    "google-vit-base", "facebook-convnext-base", "microsoft-swinv2-base",
    "timm-deit3_large",
    "Sentinel2_SwinB_MI_RGB", "Aerial_SwinB_MI",
]
K_LIST = (1, 5, 10)


# ---------------------------------------------------------------- loading
def load_split(model, dataset, split):
    """Features, class labels, source ids and series ids for one split.

    Series ids come from the COCO annotation of the original detection set,
    because crop file names keep only ``<image_id>_<object>.jpg`` and drop the
    video or sequence prefix.  When the annotation is unavailable the series id
    falls back to the source id and the caller records that the series condition
    is then identical to the source condition.
    """
    feat_dir = os.path.join(C.FEAT_DET, dataset, model, split)
    if not os.path.isdir(feat_dir):
        return None
    ser_map = C.coco_series_map(dataset, split)
    img_map = C.coco_image_map(dataset, split)
    scans = C.scan_split(dataset, split)
    feats, labels, sources, series, cropids = [], [], [], [], []
    # one .npy per class, written as "<class>_feat.npy" directly under the split
    for fn in sorted(os.listdir(feat_dir)):
        if not fn.endswith(".npy"):
            continue
        cls = fn[:-len("_feat.npy")] if fn.endswith("_feat.npy") else fn[:-4]
        p = os.path.join(feat_dir, fn)
        X = np.load(p)
        if X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        files = scans.get(cls, [])
        n = min(len(files), X.shape[0])
        if len(files) != X.shape[0] and len(files):
            C.log("    note %s/%s/%s: %d feature rows vs %d crop files, using %d"
                  % (model, dataset, cls, X.shape[0], len(files), n))
        if n == 0:
            continue
        feats.append(np.ascontiguousarray(X[:n], dtype=np.float32))
        labels += [cls] * n
        for f in files[:n]:
            cid = C.source_of(f)
            sources.append(img_map.get(cid, "cropid:" + cid))
            series.append(ser_map.get(cid, "cropid:" + cid))
            cropids.append(cid)
    if not feats:
        return None
    F = np.vstack(feats)
    F /= np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    return {"F": F, "y": np.array(labels), "src": np.array(sources),
            "ser": np.array(series), "cropid": np.array(cropids),
            "has_series": bool(ser_map), "has_file": bool(img_map)}


# ---------------------------------------------------------------- scoring
def _score_block(S, rel_ok, keep, query_labels, gallery_labels, out):
    """Accumulate retrieval statistics for one block.

    S        (B, N) similarity, float32 torch or numpy
    rel_ok   (B, N) bool, gallery label equals query label
    keep     (B, N) bool, gallery instance allowed for this query
    """
    valid = keep & rel_ok
    n_rel = valid.sum(1)
    n_gal = keep.sum(1)
    if HAS_TORCH and isinstance(S, torch.Tensor):
        neg = torch.finfo(S.dtype).min
        Sm = S.masked_fill(~keep, neg)
        order = torch.argsort(Sm, dim=1, descending=True)
        rk = torch.gather(rel_ok.to(torch.float32), 1, order)
        cum = torch.cumsum(rk, 1)
        pos = torch.arange(1, rk.shape[1] + 1, device=rk.device, dtype=rk.dtype)
        prec = cum / pos
        ap = (prec * rk).sum(1) / torch.clamp(rk.sum(1), min=1)
        stats = []
        for k in K_LIST:
            stats.append(torch.gather(rk[:, :k], 1, torch.zeros(
                (rk.shape[0], 1), dtype=torch.long, device=rk.device)).squeeze(1))
        hit = [s.cpu().numpy() for s in stats]
        ap = ap.cpu().numpy()
        n_rel = n_rel.cpu().numpy(); n_gal = n_gal.cpu().numpy()
        valid_np = valid.cpu().numpy()
    else:
        ap = np.zeros(S.shape[0]); hit = [np.zeros(S.shape[0]) for _ in K_LIST]
        for i in range(S.shape[0]):
            kp = keep[i]
            if not kp.any() or not valid[i].any():
                continue
            s = S[i][kp]
            r = rel_ok[i][kp]
            o = np.argsort(-s, kind="mergesort")
            rr = r[o]
            ap[i] = C.average_precision(rr)
            for j, k in enumerate(K_LIST):
                hit[j][i] = float(C.first_hit(rr, k))
        valid_np = np.asarray(valid)
        n_rel = np.asarray(n_rel); n_gal = np.asarray(n_gal)

    ok = valid_np.any(1)
    out["n_eval"] += int(ok.sum())
    out["n_query_total"] += int(S.shape[0])
    if ok.sum():
        out["ap"] += float(ap[ok].sum())
        for j, k in enumerate(K_LIST):
            out["R@%d" % k] += float(hit[j][ok].sum())
        # chance level on each query's own effective gallery
        for q, (rel, gal) in enumerate(zip(valid_np.sum(1), n_gal)):
            if not ok[q]:
                continue
            out["base_ap"] += C.expected_AP(int(gal), int(rel))
            for j, k in enumerate(K_LIST):
                out["base_R@%d" % k] += C.expected_R_at_k(int(gal), int(rel), k)


def _empty():
    d = {"n_eval": 0, "n_query_total": 0, "ap": 0.0, "base_ap": 0.0}
    for k in K_LIST:
        d["R@%d" % k] = 0.0
        d["base_R@%d" % k] = 0.0
    return d


def score_cell(model, dataset, max_queries=0, device="cpu", block=64):
    G = load_split(model, dataset, "train_data")
    Q = load_split(model, dataset, "val_data")
    if G is None or Q is None:
        return None
    if max_queries:
        rng = np.random.default_rng(20261117)
        keep_idx = []
        for cls in np.unique(Q["y"]):
            idx = np.flatnonzero(Q["y"] == cls)
            if idx.size > max_queries:
                idx = rng.choice(idx, max_queries, replace=False)
            keep_idx.append(idx)
        keep_idx = np.sort(np.concatenate(keep_idx))
        Q = {k: (v[keep_idx] if isinstance(v, np.ndarray) else v)
             for k, v in Q.items()}

    conds = ["none", "source"]
    if G.get("has_series") and Q.get("has_series"):
        conds.append("series")
    stats = {c: _empty() for c in conds}

    use_torch = HAS_TORCH and device.startswith("cuda") and torch.cuda.is_available()
    dev = torch.device(device) if use_torch else None
    Gt = torch.from_numpy(G["F"]).to(dev) if use_torch else None
    nq = Q["F"].shape[0]
    for i0 in range(0, nq, block):
        i1 = min(i0 + block, nq)
        qF = Q["F"][i0:i1]
        qy = Q["y"][i0:i1]; qs = Q["src"][i0:i1]; qser = Q["ser"][i0:i1]
        if use_torch:
            S = torch.from_numpy(qF).to(dev) @ Gt.T
            rel_ok = torch.from_numpy(qy[:, None] == G["y"][None, :]).to(dev)
            keep_none = torch.ones_like(rel_ok, dtype=torch.bool)
            _score_block(S, rel_ok, keep_none, qy, G["y"], stats["none"])
            keep_src = torch.from_numpy(qs[:, None] != G["src"][None, :]).to(dev)
            _score_block(S, rel_ok, keep_src, qy, G["y"], stats["source"])
            if "series" in stats:
                keep_ser = torch.from_numpy(qser[:, None] != G["ser"][None, :]).to(dev)
                _score_block(S, rel_ok, keep_ser, qy, G["y"], stats["series"])
        else:
            S = qF @ G["F"].T
            rel_ok = qy[:, None] == G["y"][None, :]
            _score_block(S, rel_ok, np.ones_like(rel_ok), qy, G["y"], stats["none"])
            _score_block(S, rel_ok, qs[:, None] != G["src"][None, :], qy, G["y"],
                         stats["source"])
            if "series" in stats:
                _score_block(S, rel_ok, qser[:, None] != G["ser"][None, :],
                             qy, G["y"], stats["series"])

    rows = []
    for c in conds:
        s = stats[c]
        n = max(s["n_eval"], 1)
        rows.append({
            "dataset": dataset, "model": model, "group": C.GROUP.get(model, "?"),
            "condition": c, "n_query": s["n_eval"],
            "n_query_skipped": s["n_query_total"] - s["n_eval"],
            "R@1": s["R@1"] / n, "R@5": s["R@5"] / n, "R@10": s["R@10"] / n,
            "mAP": s["ap"] / n,
            "base_R@1": s["base_R@1"] / n, "base_mAP": s["base_ap"] / n,
            "excess_mAP": (s["ap"] - s["base_ap"]) / n,
        })
    return rows


# ---------------------------------------------------------------- audit
def audit():
    """Three overlap definitions side by side.

    ``cropid`` reproduces the submitted audit, which compared the id embedded in
    the crop file name across splits.  That id is re-numbered from zero inside
    each split, so the comparison invents an overlap.  ``file`` compares the
    original file stems recovered from the COCO annotation and is the sound
    definition of a shared source image.  ``series`` compares the video or
    sequence prefix and is the leakage that matters for UAV-style sets.
    """
    rows = []
    for ds in C.DET_DATASETS:
        gal = C.scan_split(ds, "train_data")
        qry = C.scan_split(ds, "val_data")
        if not gal or not qry:
            continue
        gimg = C.coco_image_map(ds, "train_data")
        qimg = C.coco_image_map(ds, "val_data")
        gser = C.coco_series_map(ds, "train_data")
        qser = C.coco_series_map(ds, "val_data")
        has_file = bool(gimg and qimg)
        has_ser = bool(gser and qser)

        g_cid = {c: {C.source_of(f) for f in fs} for c, fs in gal.items()}
        g_file = {c: {gimg.get(C.source_of(f), "") for f in fs} for c, fs in gal.items()}
        g_ser = {c: {gser.get(C.source_of(f), "") for f in fs} for c, fs in gal.items()}
        n_q = n_cid = n_file = n_ser = 0
        for c, fs in qry.items():
            for f in fs:
                cid = C.source_of(f)
                n_q += 1
                if cid in g_cid.get(c, set()):
                    n_cid += 1
                if has_file and qimg.get(cid, "") in g_file.get(c, set()):
                    n_file += 1
                if has_ser and qser.get(cid, "") in g_ser.get(c, set()):
                    n_ser += 1
        rows.append({
            "dataset": ds,
            "n_gallery": sum(len(v) for v in gal.values()),
            "n_query": n_q,
            "n_cropids_gallery": 1 + max((int(x) for c in g_cid.values() for x in c
                                          if x.isdigit()), default=0),
            "n_cropids_query": 1 + max((int(x) for c in ({C.source_of(f) for f in fs}
                                                         for fs in qry.values()) for x in c
                                        if x.isdigit()), default=0),
            "n_files_gallery": len({v for s in g_file.values() for v in s if v}),
            "n_series_gallery": len({v for s in g_ser.values() for v in s if v}),
            "n_series_query": len({qser.get(C.source_of(f), "") for fs in qry.values()
                                   for f in fs}) if has_ser else 0,
            "share_same_cropid_OLD": n_cid / max(n_q, 1),
            "share_same_file": (n_file / max(n_q, 1)) if has_file else None,
            "share_same_series": (n_ser / max(n_q, 1)) if has_ser else None,
            "file_key_from_coco": has_file,
            "series_key_from_coco": has_ser,
        })
        C.log("  %-45s q=%5d  cropid=%.3f  file=%s  series=%s"
              % (ds, n_q, rows[-1]["share_same_cropid_OLD"],
                 ("%.3f" % rows[-1]["share_same_file"]) if has_file else "n/a",
                 ("%.3f" % rows[-1]["share_same_series"]) if has_ser else "n/a"))
    return rows


def group_summary(rows):
    out = []
    for g in C.GROUP_ORDER:
        for c in ("none", "source", "series"):
            sub = [r for r in rows if r["group"] == g and r["condition"] == c]
            if not sub:
                continue
            out.append({
                "group": g, "condition": c, "n_cells": len(sub),
                "n_models": len({r["model"] for r in sub}),
                "R@1": float(np.mean([r["R@1"] for r in sub])),
                "mAP": float(np.mean([r["mAP"] for r in sub])),
                "base_mAP": float(np.mean([r["base_mAP"] for r in sub])),
                "excess_mAP": float(np.mean([r["excess_mAP"] for r in sub])),
            })
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="same-source / same-series retrieval rescoring")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--max-queries", type=int, default=0,
                    help="cap queries per class (0 = all); 300 speeds up a lot")
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--quick", action="store_true",
                    help="15 representative models, 300 queries per class")
    ap.add_argument("--resume", action="store_true",
                    help="skip cells already present in R01_retrieval_conditions.csv")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--coco", default=None,
                    help="folder holding <dataset>/annotations/instances_*.json; "
                         "overrides R17_COCO")
    args = ap.parse_args()

    C.log("r01 start")
    if args.coco:
        C.set_coco(args.coco)
    if not C.preflight(("DATA", "FEAT_DET", "OUT")):
        return 2

    arows = audit()
    C.write_csv(os.path.join(C.OUT, "R01_source_audit.csv"), arows)
    if args.audit_only:
        return 0

    models = args.models or (QUICK_MODELS if args.quick else
                             [m for m in C.GROUP if m not in C.DEFECTIVE])
    datasets = args.datasets or C.DET_DATASETS
    maxq = args.max_queries or (300 if args.quick else 0)

    out_csv = os.path.join(C.OUT, "R01_retrieval_conditions.csv")
    rows, done = [], set()
    if args.resume and os.path.isfile(out_csv):
        import csv as _csv
        with open(out_csv, encoding="utf-8-sig") as f:
            for r in _csv.DictReader(f):
                done.add((r["model"], r["dataset"]))
                rows.append({k: _to_num(v) for k, v in r.items()})
        C.log("  resume: %d cells already present" % len(done))

    for model in models:
        if model in C.DEFECTIVE:
            C.log("  gate: refuse %s (object-crop features predate the correction)"
                  % model)
            continue
        for ds in datasets:
            if (model, ds) in done:
                continue
            if not os.path.isdir(os.path.join(C.FEAT_DET, ds, model)):
                C.log("  skip %s / %s (no feature directory)" % (model, ds))
                continue
            res = score_cell(model, ds, maxq, args.device, args.block)
            if not res:
                C.log("  skip %s / %s (incomplete split)" % (model, ds))
                continue
            rows += res
            for r in res:
                C.log("  %-28s %-42s %-6s R@1=%.3f mAP=%.4f (chance %.4f)"
                      % (model, ds, r["condition"], r["R@1"], r["mAP"],
                         r["base_mAP"]))
            C.write_csv(out_csv, rows)

    C.write_csv(out_csv, rows)
    gs = group_summary(rows)
    C.write_csv(os.path.join(C.OUT, "R01_group_summary.csv"), gs)

    lines = ["# Retrieval under same-source and same-series masking\n"]
    lines.append("Chance levels are recomputed on each query's own effective "
                 "gallery, so a masked score is read against the floor that "
                 "remains after masking.\n")
    lines.append("| dataset | gallery | queries | same-source share | same-series share |")
    lines.append("|---|---|---|---|---|")
    for r in arows:
        lines.append("| %s | %d | %d | %s | %s |"
                     % (r["dataset"], r["n_gallery"], r["n_query"],
                        _fmt(r.get("share_same_file")),
                        _fmt(r.get("share_same_series"))))
    lines.append("")
    if gs:
        lines.append("## Group means by condition\n")
        lines.append("| group | condition | models | R@1 | mAP | chance mAP | excess |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in gs:
            lines.append("| %s | %s | %d | %.4f | %.4f | %.4f | %+.4f |"
                         % (r["group"], r["condition"], r["n_models"], r["R@1"],
                            r["mAP"], r["base_mAP"], r["excess_mAP"]))
        lines.append("")
        lines.append("## Change from the submitted protocol\n")
        lines.append("| group | dR@1 | dmAP | dexcess |")
        lines.append("|---|---|---|---|")
        for g in C.GROUP_ORDER:
            a = [r for r in gs if r["group"] == g and r["condition"] == "none"]
            b = [r for r in gs if r["group"] == g and r["condition"] == "source"]
            if not a or not b:
                continue
            lines.append("| %s | %+.4f | %+.4f | %+.4f |"
                         % (g, b[0]["R@1"] - a[0]["R@1"], b[0]["mAP"] - a[0]["mAP"],
                            b[0]["excess_mAP"] - a[0]["excess_mAP"]))
    lines.append("")
    lines.append("## Refused checkpoints\n")
    lines.append(", ".join(C.DEFECTIVE) + " are not scored: their object-crop "
                 "features were extracted with a defective loader.\n")
    with open(os.path.join(C.OUT, "R01_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    C.log("r01 done -> %s" % C.OUT)
    return 0


def _fmt(v):
    return "n/a" if v is None or v == "" else ("%.3f" % float(v))


def _to_num(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() and abs(f) < 1e9 and "." not in str(v) else f
    except Exception:                                             # noqa: BLE001
        return v


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
