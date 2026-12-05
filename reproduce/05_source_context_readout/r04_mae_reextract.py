#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r04 -- re-extract the ViT-MAE features with a deterministic readout

Why this exists
---------------
``r03 --repeat-check`` shows that the two ViT-MAE checkpoints return a different
feature vector for the same image on two consecutive forward passes: the mean
cosine similarity between passes is 0.622 and the minimum is -0.50.  The cause is
structural.  A masked autoencoder encodes only the patches that survive the
random mask, so at the default mask ratio of 0.75 the encoder sequence is one
class token plus 49 visible patches rather than 197 tokens.  The published
extraction pools that sequence, so its "patch mean" averages a random quarter of
the image, and every downstream number for these two checkpoints is a snapshot of
one particular mask.

The deterministic readout is the one the MAE paper itself uses for evaluation:
pass a mask that hides nothing, so the encoder sees all 196 patches.  The result
is a 197-token sequence (class + 196 patches) that no longer depends on chance.

What it produces
----------------
--probe   a few images per class on one dataset, comparing the current readout
          with the unmasked one, so the size of the change is visible in minutes
--full    the full six-dataset features for both checkpoints, written to
          ``<out>/features_mae_fixed/<dataset>/<model>.npy`` plus a per-cell
          metrics table that can replace the two rows of the published summary

Usage
-----
    python r04_mae_reextract.py --probe --device cuda
    python r04_mae_reextract.py --full --device cuda
    python r04_mae_reextract.py --compare          # old vs new metrics only

Outputs
-------
    R04_probe.csv                 per-class-50 comparison on one dataset
    R04_cell_metrics.csv          per model x dataset metrics, old and new
    R04_report.md                 readable summary
"""
from __future__ import annotations

import argparse
import importlib.util
import os

import numpy as np

import r00_common as C

MAE_MODELS = ["facebook-vit-mae-base", "facebook-vit-mae-large"]
DATASETS = C.CLS_DATASETS
IMG = 224
PATCH = 16


def load_extractor():
    p = os.path.join(C.PROJECT_ROOT, "00_Step1_VFM_classification_extraction_features.py")
    spec = importlib.util.spec_from_file_location("ext00", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _transform(ext):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((ext.IMAGE_SIZE, ext.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=ext.IMAGE_MEAN, std=ext.IMAGE_STD)])


def _list(dataset, per_class):
    root = os.path.join(C.DATA, dataset)
    if not os.path.isdir(root):
        return [], np.array([]), []
    classes = sorted(d for d in os.listdir(root)
                     if os.path.isdir(os.path.join(root, d)))
    rng = np.random.default_rng(20261117)
    ps, ys = [], []
    for i, c in enumerate(classes):
        d = os.path.join(root, c)
        fs = sorted(f for f in os.listdir(d)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif")))
        if per_class and len(fs) > per_class:
            fs = [fs[j] for j in rng.choice(len(fs), per_class, replace=False)]
        ps += [os.path.join(d, f) for f in fs]
        ys += [i] * len(fs)
    return ps, np.array(ys), classes


def _forward(model, paths, device, ext, unmasked):
    """Return the pooled feature matrix under one of the two readouts."""
    import torch
    from PIL import Image
    tf = _transform(ext)
    x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths]).to(device)
    n_patch = (IMG // PATCH) ** 2
    if unmasked:
        bmp = torch.zeros(x.shape[0], n_patch, dtype=torch.bool, device=device)
        with torch.no_grad():
            out = model.vit(pixel_values=x, bool_masked_pos=bmp,
                            output_hidden_states=True)
    else:
        with torch.no_grad():
            out = model.vit(pixel_values=x, output_hidden_states=True)
    t = out.last_hidden_state
    if t.dim() == 4:
        t = t.flatten(2).transpose(1, 2)
    t = t[:, 1:, :]                      # drop the class token
    v = t.mean(1).detach().cpu().numpy().astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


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


def _old_value(model, dataset, key):
    """Reference value for the two MAE checkpoints.

    Two sources are tried, in order.  The first is ``R03_readout_cells.csv``
    written by the repeat audit, which carries the published readout on the same
    sampled images and is therefore on the same footing as the new number.  The
    second is the per-dataset published summary, which exists only on the machine
    that holds the manuscript.
    """
    import csv
    p = os.path.join(C.OUT, "R03_readout_cells.csv")
    if os.path.isfile(p):
        with open(p, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r.get("model") == model and r.get("dataset") == dataset
                        and r.get("readout") == "published"):
                    try:
                        return float(r[{"R3": "R3", "H_var": "H_var",
                                        "knn_top1": "knn_top1",
                                        "NMI": "NMI"}[key]])
                    except Exception:                             # noqa: BLE001
                        pass
    cands = [os.environ.get("R17_TABLES"),
             os.path.normpath(os.path.join(
                 C.REPO, "..", "08_Manuscript_latex_ISPRS",
                 "supporting_materials", "tables"))]
    for d in cands:
        if not d:
            continue
        q = os.path.join(d, "feature_space_metrics_summary_per_dataset.csv")
        if not os.path.isfile(q):
            continue
        with open(q, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["model"] == model and r["dataset"] == dataset:
                    col = {"R3": "R3", "H_var": "H_var",
                           "knn_top1": "knn5", "NMI": "NMI"}[key]
                    try:
                        return float(r[col])
                    except Exception:                             # noqa: BLE001
                        return None
    return None


def probe(models, dataset, per_class, device, ext):
    """Compare the current readout against the unmasked one on a small sample."""
    rows = []
    paths, y, classes = _list(dataset, per_class)
    if not paths:
        C.log("  %s not found" % dataset)
        return rows
    C.log("  %s: %d images, %d classes" % (dataset, len(paths), len(classes)))
    batch = 32
    for mk in models:
        cfg = ext.config.VFM_MODELS.get(mk)
        if cfg is None:
            C.log("  skip %s" % mk)
            continue
        from models.torch_model import init_transformers_model
        model, proc = init_transformers_model(ext.CUSTOM_CACHE_DIR, cfg["model_name"],
                                              ext.IMAGE_SIZE, device)
        model = model.eval()
        acc = {"masked": [], "unmasked": []}
        for i0 in range(0, len(paths), batch):
            pb = paths[i0:i0 + batch]
            for tag, unmasked in (("masked", False), ("unmasked", True)):
                acc[tag].append(_forward(model, pb, device, ext, unmasked))
        for tag in ("masked", "unmasked"):
            F = _l2(np.vstack(acc[tag]))
            m = _metrics(F, y)
            row = {"dataset": dataset, "model": mk, "readout": tag,
                   "n_images": int(F.shape[0]), "dim": int(F.shape[1])}
            row.update({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in m.items()})
            rows.append(row)
            C.log("    %-9s R3=%.3f Hvar=%.3f kNN=%.1f NMI=%.3f"
                  % (tag, m["R3"], m["H_var"], m["knn_top1"], m["NMI"]))
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                                         # noqa: BLE001
            pass
    return rows


def full(models, datasets, device, ext, per_class=0):
    """Extract the unmasked features and score them per dataset."""
    feat_root = os.path.join(C.OUT, "features_mae_fixed")
    os.makedirs(feat_root, exist_ok=True)
    rows = []
    for mk in models:
        cfg = ext.config.VFM_MODELS.get(mk)
        if cfg is None:
            continue
        from models.torch_model import init_transformers_model
        model, proc = init_transformers_model(ext.CUSTOM_CACHE_DIR, cfg["model_name"],
                                              ext.IMAGE_SIZE, device)
        model = model.eval()
        for ds in datasets:
            paths, y, classes = _list(ds, per_class)
            if not paths:
                C.log("  %s not found" % ds)
                continue
            parts = []
            for i0 in range(0, len(paths), 32):
                parts.append(_forward(model, paths[i0:i0 + 32], device, ext, True))
                if (i0 // 32) % 20 == 0:
                    C.log("    %s %s %d/%d" % (mk, ds, i0, len(paths)))
            F = _l2(np.vstack(parts))
            d = os.path.join(feat_root, ds)
            os.makedirs(d, exist_ok=True)
            np.save(os.path.join(d, mk + ".npy"), F.astype(np.float32))
            np.save(os.path.join(d, mk + "_labels.npy"), y)
            m = _metrics(F, y)
            row = {"dataset": ds, "model": mk, "n_images": int(F.shape[0]),
                   "dim": int(F.shape[1])}
            row.update({k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in m.items()})
            rows.append(row)
            C.log("    %s %s R3=%.4f Hvar=%.4f kNN=%.2f"
                  % (mk, ds, m["R3"], m["H_var"], m["knn_top1"]))
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                                         # noqa: BLE001
            pass
    return rows


def compare(rows):
    """Old published value against the new unmasked value, where both exist."""
    out = []
    for r in rows:
        if r.get("readout", "unmasked") != "unmasked":
            continue
        rec = {"dataset": r["dataset"], "model": r["model"]}
        for k in ("R3", "H_var", "knn_top1", "NMI"):
            old = _old_value(r["model"], r["dataset"], k)
            rec["old_" + k] = old
            rec["new_" + k] = r[k]
            rec["d_" + k] = (r[k] - old) if (old is not None and r[k] == r[k]) else None
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser(description="deterministic ViT-MAE re-extraction")
    ap.add_argument("--models", nargs="*", default=MAE_MODELS)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--per-class", type=int, default=50,
                    help="probe only: images per class (0 = all)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()

    C.log("r04 start")
    if not C.preflight(("DATA", "OUT")):
        return 2
    try:
        ext = load_extractor()
    except Exception as e:                                        # noqa: BLE001
        C.log("cannot import the extraction module (%s: %s)" % (type(e).__name__, e))
        return 2

    if args.compare:
        p = os.path.join(C.OUT, "R04_cell_metrics.csv")
        import csv
        if not os.path.isfile(p):
            C.log("R04_cell_metrics.csv not found; run --full first")
            return 2
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        rows = [{k: (float(v) if k not in ("dataset", "model") and v not in ("", None)
                     else v) for k, v in r.items()} for r in rows]
        cmp_rows = compare(rows)
        C.write_csv(os.path.join(C.OUT, "R04_old_vs_new.csv"), cmp_rows)
        for r in cmp_rows:
            C.log("  %-24s %-8s dR3=%s dkNN=%s"
                  % (r["model"], r["dataset"],
                     ("%+.4f" % r["d_R3"]) if r["d_R3"] is not None else "n/a",
                     ("%+.2f" % r["d_knn_top1"]) if r["d_knn_top1"] is not None else "n/a"))
        return 0

    if args.probe:
        ds = args.datasets[0] if args.datasets else "AID"
        rows = probe(args.models, ds, args.per_class, args.device, ext)
        C.write_csv(os.path.join(C.OUT, "R04_probe.csv"), rows)
        old = [r for r in rows if r["readout"] == "masked"]
        new = [r for r in rows if r["readout"] == "unmasked"]
        for a, b in zip(old, new):
            C.log("  %-24s R3 %+.4f  Hvar %+.4f  kNN %+.2f"
                  % (a["model"], b["R3"] - a["R3"], b["H_var"] - a["H_var"],
                     b["knn_top1"] - a["knn_top1"]))
        return 0

    if args.full:
        rows = full(args.models, args.datasets, args.device, ext, args.per_class)
        C.write_csv(os.path.join(C.OUT, "R04_cell_metrics.csv"), rows)
        cmp_rows = compare(rows)
        if cmp_rows:
            C.write_csv(os.path.join(C.OUT, "R04_old_vs_new.csv"), cmp_rows)
        lines = ["# Deterministic ViT-MAE re-extraction\n",
                 "The unmasked readout hides no patch, so the encoder sees all "
                 "196 patches and the feature no longer depends on a random mask.\n",
                 "| dataset | model | R3 | Hvar | kNN | NMI |",
                 "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append("| %s | %s | %.4f | %.4f | %.2f | %.4f |"
                         % (r["dataset"], r["model"], r["R3"], r["H_var"],
                            r["knn_top1"], r["NMI"] if r["NMI"] == r["NMI"] else -1))
        with open(os.path.join(C.OUT, "R04_report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        C.log("r04 done -> %s" % C.OUT)
        return 0

    C.log("nothing to do; pass --probe, --full or --compare")
    return 1


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
