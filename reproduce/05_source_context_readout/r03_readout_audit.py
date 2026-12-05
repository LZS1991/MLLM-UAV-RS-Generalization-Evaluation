#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r03 -- readout and token-structure audit

Three questions the reviewers raised about the readout
------------------------------------------------------
1. Does the MTP architecture provide a class token?  If it does not, the
   patch-mean readout is not a choice and a "class-token control" cannot be run
   for it.
2. Which tokens does the published extraction actually remove before pooling?
   The answer differs by family, so it is reconstructed here per path.
3. How much does the readout move the reported geometry and downstream scores?
   This bounds every group ranking stated under a fixed readout.

How it works
------------
The published extraction runs through four forward paths and they do not remove
the same tokens:

  dinov3        utils.feature_extraction.dinov3_extract_features
                -> last_hidden_state[:, 1+4:, :]     (class AND 4 registers out)
  google-vit / beit / vit-mae
                transformers_extract_features
                -> hidden_states[-1][:, 1:, :] when the token count is not a
                   perfect square, otherwise all tokens
  timm (deit3, eva02)
                timm_extract_features, same perfect-square rule
  MTP           RVSA_MTP.forward -> pure patch sequence, no class token

The script reads the raw token tensor of one forward pass, derives which slice
the published rule keeps, and scores three readouts on the same images: the
class token where one exists, the published patch mean, and the mean over all
non-class tokens, which isolates the register contribution where registers exist.

Usage
-----
    python r03_readout_audit.py --audit          # token structure only (fast)
    python r03_readout_audit.py                  # structure + readout contrast
    python r03_readout_audit.py --models DINOv3-ViT-Base-lvd1689m --per-class 100

Outputs
-------
    R03_token_structure.csv   token count, published removal rule, kept tokens
    R03_readout_cells.csv     metrics per model x dataset x readout
    R03_report.md             readable summary
"""
from __future__ import annotations

import argparse
import importlib.util
import os

import numpy as np

import r00_common as C

# model_key substring -> forward path used by the published extraction
BACKENDS = [
    ("dinov3", "hf_dinov3"),
    ("google-vit", "hf_proc"),
    ("microsoft-beit", "hf_proc"),
    ("facebook-vit-mae", "hf_proc"),
    ("timm-deit3", "timm"),
    ("timm-eva02", "timm"),
    ("mtp_vit", "mtp"),
]
DEFAULT_MODELS = [
    "DINOv3-ViT-Base-lvd1689m",
    "DINOv3-ViT-Large-lvd1689m",
    "DINOv3-ViT-Large-sat493m",
    "microsoft-beit-base",
    "microsoft-beit-large",
    "facebook-vit-mae-large",
    "google-vit-base",
    "google-vit-large",
    "timm-deit3_large",
    "timm-eva02-large",
    "MTP_ViT_B_RVSA",
    "MTP_ViT_L_RVSA",
]
DATASETS = ["AID", "HelloRS32"]


def backend_of(model_key):
    k = model_key.lower()
    for sub, b in BACKENDS:
        if sub in k:
            return b
    return None


def load_extractor():
    p = os.path.join(C.PROJECT_ROOT, "00_Step1_VFM_classification_extraction_features.py")
    spec = importlib.util.spec_from_file_location("ext00", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- model build
def build_module(model_key, cfg, device, ext):
    """Instantiate one checkpoint with the same loader the published run used."""
    name = cfg["model_name"]
    b = backend_of(model_key)
    if b == "hf_dinov3":
        from utils.feature_extraction import init_huggingface_model
        m = init_huggingface_model(ext.CUSTOM_CACHE_DIR, name, device)
        return m.eval(), None, b
    if b == "hf_proc":
        from models.torch_model import init_transformers_model
        m, proc = init_transformers_model(ext.CUSTOM_CACHE_DIR, name,
                                          ext.IMAGE_SIZE, device)
        if m is None:
            raise RuntimeError("init_transformers_model returned no model for %s" % name)
        return m.eval(), proc, b
    if b == "timm":
        from models.torch_model import init_timm_model
        m, _ = init_timm_model(ext.CUSTOM_CACHE_DIR, name, ext.IMAGE_SIZE, device)
        return m.eval(), None, b
    if b == "mtp":
        from models.torch_model import init_mtp_vit_model
        m, _ = init_mtp_vit_model(ext.TORCH_WEIGHTS_PATH, name, device)
        # RVSA_MTP.__init__ runs _init_weights and fix_init_weight but never calls
        # init_weights(), so the checkpoint in ``pretrained`` is not loaded by the
        # constructor alone: the returned network carries the truncated-normal
        # initialisation.  That is the defect recorded in SM S7.  Calling
        # init_weights() here loads the checkpoint, which is what the corrected
        # release did, so the metrics below are comparable with the paper.  If the
        # call fails the structure audit is still valid, because the number of
        # tokens is a property of the architecture.
        loaded = False
        try:
            if hasattr(m, "init_weights"):
                m.init_weights()
                loaded = True
        except Exception as e:                                    # noqa: BLE001
            C.log("    note: init_weights() failed (%s: %s); weights stay at their "
                  "random initialisation and the metrics below are not comparable "
                  "with the paper" % (type(e).__name__, e))
        m = m.to(device).eval()
        m._r03_weights_loaded = loaded
        return m, None, b
    return None, None, None


def _transform(ext):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((ext.IMAGE_SIZE, ext.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=ext.IMAGE_MEAN, std=ext.IMAGE_STD)])


def _batch(paths, ext, device):
    import torch
    from PIL import Image
    tf = _transform(ext)
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in paths]).to(device)


def tokens_of(model, proc, backend, paths, device, ext, model_key=""):
    """Return (main_tokens, published_tokens, note) as numpy.

    ``published_tokens`` is what the published extraction actually pools;
    ``main_tokens`` is the encoder sequence that the same checkpoint exposes.
    They coincide for every family, including ViT-MAE: a masked autoencoder
    encodes only the visible patches, so its encoder sequence is already one
    class token plus 49 visible patches under the default mask ratio.
    """
    import torch
    from PIL import Image

    def _pick(out):
        t = getattr(out, "last_hidden_state", None)
        if t is None:
            hs = getattr(out, "hidden_states", None)
            if hs is None:
                raise RuntimeError("output %s carries no token tensor"
                                   % type(out).__name__)
            t = hs[-1]
        if t.dim() == 4:                     # convnext-style feature map
            t = t.flatten(2).transpose(1, 2)
        return t

    if backend == "hf_dinov3":
        with torch.no_grad():
            out = model(pixel_values=_batch(paths, ext, device),
                        output_hidden_states=True)
        t = _pick(out)
        return t.detach().cpu().numpy(), None, ""
    if backend == "hf_proc":
        imgs = [Image.open(p).convert("RGB") for p in paths]
        inp = proc(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        t_pub = _pick(out).detach().cpu().numpy()
        t_main, note = t_pub, ""
        if "vit-mae" in model_key.lower():
            enc_model = getattr(model, "vit", None)
            if enc_model is None:
                note = ("%s exposes no .vit attribute, so the encoder sequence "
                        "could not be read; the published %d tokens were used"
                        % (type(model).__name__, t_pub.shape[1]))
            else:
                try:
                    with torch.no_grad():
                        enc = enc_model(pixel_values=inp["pixel_values"],
                                        output_hidden_states=True)
                    e = enc.last_hidden_state
                    if e.dim() == 4:
                        e = e.flatten(2).transpose(1, 2)
                    e = e.detach().cpu().numpy()
                    if e.shape[1] != t_pub.shape[1]:
                        t_main = e
                        note = ("published path pools %d tokens; the encoder "
                                "sequence has %d" % (t_pub.shape[1], t_main.shape[1]))
                    else:
                        note = ("encoder and published sequences both have %d tokens, "
                                "which is one class token plus the visible patches of "
                                "a random mask" % t_pub.shape[1])
                except Exception as ex:                           # noqa: BLE001
                    note = ("encoder forward failed (%s: %s); published tokens used"
                            % (type(ex).__name__, ex))
        return t_main, t_pub, note
    if backend == "timm":
        with torch.no_grad():
            t = model.forward_features(_batch(paths, ext, device))
        if t.dim() == 4:
            t = t.flatten(2).transpose(1, 2)
        return t.detach().cpu().numpy(), None, ""
    if backend == "mtp":
        with torch.no_grad():
            t = model(_batch(paths, ext, device))
        return t.detach().cpu().numpy(), None, ""
    return None, None, ""


def patch_size_of(model, backend, tokens, ext):
    if backend in ("hf_dinov3", "hf_proc"):
        cfg = getattr(model, "config", None)
        ps = getattr(cfg, "patch_size", None)
        if ps:
            return int(ps)
    pe = getattr(model, "patch_embed", None)
    if pe is not None:
        ps = getattr(pe, "patch_size", None)
        if isinstance(ps, (tuple, list)):
            return int(ps[0])
        if ps:
            return int(ps)
    n = tokens.shape[1]
    for ps in (14, 16, 8, 32):
        if n >= (ext.IMAGE_SIZE // ps) ** 2:
            return ps
    return 16


# ---------------------------------------------------------------- published rule
def published_rule(model_key, n_tokens, patch, img, visible_only=False):
    """Which tokens the published extraction keeps, and why.

    ``visible_only=True`` describes the ViT-MAE path.  A masked autoencoder
    encodes only the patches that survive the random mask, so the encoder
    sequence of a 224 px input with patch 16 and a mask ratio of 0.75 is one
    class token plus 49 visible patches, not 197 tokens.  The published code
    pools that sequence, so its patch mean is taken over a random quarter of the
    image rather than over all 196 patches.
    """
    npatch = (img // patch) ** 2
    extra = n_tokens - npatch
    if visible_only:
        return {"rule": "encoder of the visible patches only (random mask, ratio 0.75)",
                "keep": slice(0, None), "n_keep": n_tokens,
                "n_cls": 1, "n_reg": 0,
                "structure": "masked-encoder(1 cls + %d visible)" % max(n_tokens - 1, 0)}
    if "dinov3" in model_key.lower():
        keep = slice(5, None) if extra == 5 else slice(1, None)
        return {"rule": "class token and 4 registers removed",
                "keep": keep, "n_keep": n_tokens - (5 if extra == 5 else 1),
                "n_cls": 1 if extra in (1, 5) else 0,
                "n_reg": 4 if extra == 5 else 0,
                "structure": "class+patch+4reg" if extra == 5 else "tokens=%d" % n_tokens}
    if "mtp_vit" in model_key.lower():
        return {"rule": "all tokens (architecture has no class token)",
                "keep": slice(0, None), "n_keep": n_tokens,
                "n_cls": 0, "n_reg": 0, "structure": "pure-patch"}
    if extra == 0:
        return {"rule": "no class token to remove", "keep": slice(0, None),
                "n_keep": n_tokens, "n_cls": 0, "n_reg": 0,
                "structure": "pure-patch"}
    if extra == 1:
        return {"rule": "one leading token removed (not a perfect square)",
                "keep": slice(1, None), "n_keep": n_tokens - 1,
                "n_cls": 1, "n_reg": 0, "structure": "class+patch"}
    if extra == 5:
        return {"rule": "one leading token removed; 4 extra tokens stay in the mean",
                "keep": slice(1, None), "n_keep": n_tokens - 1,
                "n_cls": 1, "n_reg": 4,
                "structure": "class+patch+4reg (general path keeps the registers)"}
    return {"rule": "layout not recognised; all tokens kept", "keep": slice(0, None),
            "n_keep": n_tokens, "n_cls": None, "n_reg": None,
            "structure": "other(extra=%d)" % extra}


def readouts(tokens, info, n_tokens):
    out = {}
    n_cls = info["n_cls"] or 0
    if n_cls:
        out["cls"] = tokens[:, 0, :]
    out["published"] = tokens[:, info["keep"], :].mean(1)
    if info["n_reg"]:
        # what the mean would be if the registers were removed as well
        out["no_reg"] = tokens[:, (1 if n_cls else 0):n_tokens - info["n_reg"], :].mean(1)
    return out


def l2(X):
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def score_readout(F, y):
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


def list_images(dataset, per_class):
    root = os.path.join(C.DATA, dataset)
    if not os.path.isdir(root):
        return [], np.array([])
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
    return ps, np.array(ys)


def _probe_images(ext):
    for ds in C.CLS_DATASETS:
        root = os.path.join(C.DATA, ds)
        if not os.path.isdir(root):
            continue
        for c in sorted(os.listdir(root)):
            d = os.path.join(root, c)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif")):
                    return [os.path.join(d, f)]
    return []


def repeat_check(models, dataset, n_images, device, ext):
    """Run the same images twice and compare the pooled features.

    A deterministic readout returns the same vector for the same image.  A
    readout that depends on a random mask does not, and the cosine similarity of
    the two passes is then below one.  This is the decisive test for whether a
    checkpoint's published features are reproducible at all.
    """
    import torch
    rows = []
    paths, _y = list_images(dataset, 0)
    if not paths:
        C.log("  no images in %s" % dataset)
        return rows
    rng = np.random.default_rng(20261117)
    if len(paths) > n_images:
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]
    for mk in models:
        cfg = ext.config.VFM_MODELS.get(mk)
        b = backend_of(mk)
        if cfg is None or b is None:
            continue
        C.log("  repeat %s" % mk)
        try:
            model, proc, backend = build_module(mk, cfg, device, ext)
        except Exception as e:                                    # noqa: BLE001
            C.log("    load failed: %s: %s" % (type(e).__name__, e))
            continue
        feats = []
        for rep in range(2):
            tm, tp, _ = tokens_of(model, proc, backend, paths, device, ext, mk)
            feats.append(tp if tp is not None else tm)
        A, B = l2(feats[0]), l2(feats[1])
        if A.shape != B.shape:
            C.log("    two passes returned different shapes %s vs %s"
                  % (A.shape, B.shape))
            rows.append({"model": mk, "dataset": dataset, "n_images": len(paths),
                         "cos_mean": None, "cos_min": None, "identical": False,
                         "note": "shape changed between passes"})
            continue
        cos = (A * B).sum(1)
        row = {"model": mk, "dataset": dataset, "n_images": int(len(paths)),
               "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
               "identical": bool(np.allclose(feats[0], feats[1])),
               "note": ""}
        rows.append(row)
        C.log("    cos mean=%.6f min=%.6f identical=%s"
              % (row["cos_mean"], row["cos_min"], row["identical"]))
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:                                         # noqa: BLE001
            pass
    return rows


def _read_csv(path):
    import csv as _csv
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8-sig") as f:
        return list(_csv.DictReader(f))


def _num(v):
    try:
        f = float(v)
        return int(f) if abs(f - round(f)) < 1e-9 else f
    except Exception:                                             # noqa: BLE001
        return v


def report_only():
    """Rebuild the markdown report from the CSVs, without touching a model."""
    C.log("r03 report-only")
    struct_rows = [{k: _num(v) for k, v in r.items()}
                   for r in _read_csv(os.path.join(C.OUT, "R03_token_structure.csv"))]
    cells = [{k: _num(v) for k, v in r.items()}
             for r in _read_csv(os.path.join(C.OUT, "R03_readout_cells.csv"))]
    if not struct_rows:
        C.log("  R03_token_structure.csv not found; run the audit first")
        return 2
    _write_report(struct_rows, cells)
    C.log("r03 done -> %s" % C.OUT)
    return 0


def main():
    ap = argparse.ArgumentParser(description="readout and token-structure audit")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=DATASETS)
    ap.add_argument("--per-class", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--audit", action="store_true", help="token structure only")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild R03_report.md from the two CSVs already in OUT")
    ap.add_argument("--repeat-check", action="store_true",
                    help="run the same images twice and report feature stability")
    ap.add_argument("--repeat-n", type=int, default=64)
    args = ap.parse_args()
    if args.report_only:
        return report_only()

    C.log("r03 start")
    if not C.preflight(("DATA", "OUT")):
        return 2
    try:
        ext = load_extractor()
    except Exception as e:                                        # noqa: BLE001
        import traceback
        C.log("cannot import the extraction module (%s: %s)." % (type(e).__name__, e))
        for line in traceback.format_exc().strip().splitlines()[-6:]:
            print("    " + line, flush=True)
        C.log("r03 needs torch, torchvision, transformers and timm.  Nothing was written.")
        return 2

    models = args.models or DEFAULT_MODELS
    if args.repeat_check:
        ds = args.datasets[0] if args.datasets else DATASETS[0]
        rows = repeat_check(models, ds, args.repeat_n, args.device, ext)
        C.write_csv(os.path.join(C.OUT, "R03_repeat_check.csv"), rows)
        bad = [r["model"] for r in rows if r.get("identical") is False]
        C.log("  non-deterministic readouts: %s" % (", ".join(bad) if bad else "none"))
        return 0

    datasets = []
    if not args.audit:
        for ds in args.datasets:
            p, yy = list_images(ds, args.per_class)
            C.log("  %s: %d images, %d classes" % (ds, len(p), len(set(yy.tolist()))))
            if p:
                datasets.append((ds, p, yy))

    struct_rows, cells = [], []
    for mk in models:
        cfg = ext.config.VFM_MODELS.get(mk)
        if cfg is None:
            C.log("  skip %s (not in VFM_MODELS)" % mk)
            continue
        b = backend_of(mk)
        if b is None:
            C.log("  skip %s (no token-level path in the published extraction; the "
                  "RSP, SatMAEPP and Swin families are scored through their own "
                  "readout and are outside this audit)" % mk)
            continue
        C.log("  loading %s (%s)" % (mk, b))
        try:
            model, proc, backend = build_module(mk, cfg, args.device, ext)
        except Exception as e:                                    # noqa: BLE001
            import traceback
            C.log("    FAILED to load: %s: %s" % (type(e).__name__, e))
            for line in traceback.format_exc().strip().splitlines()[-4:]:
                print("      " + line, flush=True)
            struct_rows.append({"model": mk, "backend": b, "error": str(e)[:120]})
            continue
        probe = datasets[0][1][:1] if datasets else _probe_images(ext)
        if not probe:
            C.log("    no probe image found; skipped")
            continue
        try:
            t_main, t_pub, note = tokens_of(model, proc, backend, probe,
                                            args.device, ext, mk)
        except Exception as e:                                    # noqa: BLE001
            import traceback
            C.log("    FAILED forward: %s: %s" % (type(e).__name__, e))
            for line in traceback.format_exc().strip().splitlines()[-4:]:
                print("      " + line, flush=True)
            struct_rows.append({"model": mk, "backend": b, "error": str(e)[:120]})
            continue
        if t_main is None:
            continue
        tok = t_pub if t_pub is not None else t_main
        ps = patch_size_of(model, backend, t_main, ext)
        vis = "vit-mae" in mk.lower()
        info = published_rule(mk, tok.shape[1], ps, ext.IMAGE_SIZE, visible_only=vis)
        info_enc = published_rule(mk, t_main.shape[1], ps, ext.IMAGE_SIZE,
                                  visible_only=vis)
        row = {"model": mk, "backend": b, "patch_size": ps,
               "n_tokens_encoder": int(t_main.shape[1]),
               "n_tokens_published": int(tok.shape[1]),
               "n_patch": (ext.IMAGE_SIZE // ps) ** 2,
               "structure": info["structure"], "n_cls": info["n_cls"],
               "n_reg": info["n_reg"], "published_rule": info["rule"],
               "n_kept": info["n_keep"], "dim": int(t_main.shape[2]),
               "note": note or ""}
        if mk in C.DEFECTIVE:
            wl = getattr(model, "_r03_weights_loaded", None)
            tag = ("checkpoint loaded via init_weights(); metrics comparable"
                   if wl else
                   "random initialisation, metrics not comparable; structure only")
            row["note"] = (row["note"] + "; " if row["note"] else "") + tag
        struct_rows.append(row)
        C.log("    encoder=%d published=%d patch=%d kept=%d | %s"
              % (t_main.shape[1], tok.shape[1], row["n_patch"], info["n_keep"],
                 info["rule"]))
        if note:
            C.log("    WARNING " + note)
        C.write_csv(os.path.join(C.OUT, "R03_token_structure.csv"), struct_rows)

        if args.audit or not datasets:
            del model
            continue
        variants = [("encoder", info_enc)]
        if tok.shape[1] != t_main.shape[1]:
            variants.append(("published", info))
        for ds, plist, yy in datasets:
            for vname, vinfo in variants:
                acc = None
                for i0 in range(0, len(plist), args.batch):
                    try:
                        tm, tp, _ = tokens_of(model, proc, backend,
                                              plist[i0:i0 + args.batch],
                                              args.device, ext, mk)
                    except Exception as e:                        # noqa: BLE001
                        C.log("    forward failed on %s: %s: %s"
                              % (ds, type(e).__name__, e))
                        acc = None
                        break
                    if vname == "published":
                        tk = tp if tp is not None else tm
                    else:
                        tk = tm
                    if tk is None:
                        acc = None
                        break
                    r = readouts(tk, vinfo, tk.shape[1])
                    if acc is None:
                        acc = {k: [] for k in r}
                    for k, v in r.items():
                        acc[k].append(v)
                if acc is None:
                    continue
                for kind, chunks in acc.items():
                    label = kind if vname == "encoder" else "pub_" + kind
                    F = l2(np.vstack(chunks))
                    m = score_readout(F, yy)
                    cell = {"dataset": ds, "model": mk, "readout": label,
                            "n_images": int(F.shape[0]), "dim": int(F.shape[1])}
                    cell.update({k: (round(v, 6) if isinstance(v, float) else v)
                                 for k, v in m.items()})
                    cells.append(cell)
                    C.log("    %-12s R3=%.3f Hvar=%.3f kNN=%.1f"
                          % (label, m["R3"], m["H_var"], m["knn_top1"]))
                C.write_csv(os.path.join(C.OUT, "R03_readout_cells.csv"), cells)
        del model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:                                         # noqa: BLE001
            pass

    C.write_csv(os.path.join(C.OUT, "R03_token_structure.csv"), struct_rows)
    if cells:
        C.write_csv(os.path.join(C.OUT, "R03_readout_cells.csv"), cells)

    _write_report(struct_rows, cells)
    C.log("r03 done -> %s" % C.OUT)
    return 0


def _write_report(struct_rows, cells):
    lines = ["# Readout and token-structure audit\n"]
    lines.append("The token count of one forward pass, together with the patch "
                 "size, decides what the published extraction keeps. `kept` is the "
                 "number of tokens that actually enter the patch mean.\n")
    lines.append("| model | path | patch | tokens (encoder) | tokens (published) | "
                 "structure | published rule | kept |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in struct_rows:
        if "published_rule" not in r:
            lines.append("| %s | %s | - | - | - | load/forward failed: %s | - | - |"
                         % (r["model"], r.get("backend", "?"), r.get("error", "")[:60]))
            continue
        st = str(r["structure"])
        if st.startswith("decoder(visible="):
            # CSV written by the version that mislabelled the masked encoder
            try:
                n = int(st.split("=")[1].rstrip(")"))
                st = "masked-encoder(1 cls + %d visible)" % max(n - 1, 0)
            except Exception:                                     # noqa: BLE001
                pass
        rule = str(r["published_rule"])
        if rule.startswith("decoder hidden state"):
            rule = "encoder of the visible patches only (random mask, ratio 0.75)"
        lines.append("| %s | %s | %d | %d | %d | %s | %s | %d |"
                     % (r["model"], r["backend"], r["patch_size"],
                        r.get("n_tokens_encoder", r.get("n_tokens", 0)),
                        r.get("n_tokens_published", r.get("n_tokens", 0)),
                        st, rule, r["n_kept"]))
        if r.get("note"):
            lines.append("| ^ | ^ | ^ | ^ | ^ | %s | ^ | ^ |" % r["note"].replace("|", "/"))
    if cells:
        lines.append("")
        lines.append("## Readout contrast\n")
        lines.append("`published` is what the manuscript reports; `cls` is the class "
                     "token where one exists; `no_reg` removes the register tokens as "
                     "well and therefore isolates their contribution.\n")
        lines.append("| dataset | model | readout | R3 | Hvar | kNN | NMI |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in cells:
            lines.append("| %s | %s | %s | %.3f | %.3f | %.1f | %.3f |"
                         % (r["dataset"], r["model"], r["readout"], r["R3"],
                            r["H_var"], r["knn_top1"], r["NMI"]))
    with open(os.path.join(C.OUT, "R03_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
