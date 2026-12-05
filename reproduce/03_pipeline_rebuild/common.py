# -*- coding: utf-8 -*-
"""Shared utilities for the 03_pipeline_rebuild recomputation package.

All metric definitions here are copied from the archived pipeline so that the
recomputed values are comparable with the published tables:

  PCA geometry      00/05_Step*  : z-score (ddof=0) -> explained_variance_ratio_
                                   R1 = v[0], R3 = sum(v[:3]), H_var = -sum(v ln v)
  Frechet           05_Step2     : pooled z-score of the two datasets, cov ddof=1,
                                   d2 = ||mu_A-mu_B||^2 + Tr(SA+SB-2(SA^.5 SB SA^.5)^.5)
  CKA               06_Step1     : per-model StandardScaler, linear CKA, full sample
  SEP               10_Step1     : 1-D FFT along the feature axis, K log bins,
                                   LC = sum of the 3 lowest bins, H_spec = normalised
                                   entropy, SD = KL to uniform
  k-NN              07_Step2_01  : cosine, temperature 0.07, StratifiedShuffleSplit
                                   (5 x 0.3, random_state=42), k in {1,5,10,20}
  clustering        07_Step1     : z-score -> k-means (k = #classes), 5 seeds,
                                   NMI / ARI / silhouette
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import time

import numpy as np

# --------------------------------------------------------------------------
# collection definition (32 backbones x 6 image-level datasets)
# --------------------------------------------------------------------------
MODEL_META = {
    "DINOv3-ViT-Base-lvd1689m": ("SS-Discriminative", "NaturalScene"),
    "DINOv3-ViT-Large-lvd1689m": ("SS-Discriminative", "NaturalScene"),
    "DINOv3-ViT-Large-sat493m": ("SS-Discriminative", "RemoteSensingSat"),
    "RSP-RN-50": ("SS-Discriminative", "RemoteSensingSat"),
    "RSP-Swin-T": ("SS-Discriminative", "RemoteSensingSat"),
    "RSP-VitAEv2-S": ("SS-Discriminative", "RemoteSensingSat"),
    "facebook-vit-mae-base": ("MIM", "NaturalScene"),
    "facebook-vit-mae-large": ("MIM", "NaturalScene"),
    "microsoft-beit-base": ("MIM", "NaturalScene"),
    "microsoft-beit-large": ("MIM", "NaturalScene"),
    "timm-eva02-base": ("MIM", "NaturalScene"),
    "timm-eva02-large": ("MIM", "NaturalScene"),
    "SatMAEPP_rgb": ("MIM", "RemoteSensingSat"),
    "SelectiveMAE-ViT-Base-13M": ("MIM", "RemoteSensingSat"),
    "SelectiveMAE-ViT-Base-4M": ("MIM", "RemoteSensingSat"),
    "SelectiveMAE-ViT-Large-13M": ("MIM", "RemoteSensingSat"),
    "SelectiveMAE-ViT-Large-4M": ("MIM", "RemoteSensingSat"),
    "GFM_SwinB": ("MIM", "RemoteSensingSat"),
    "facebook-convnext-base": ("Supervised", "NaturalScene"),
    "facebook-convnext-large": ("Supervised", "NaturalScene"),
    "google-vit-base": ("Supervised", "NaturalScene"),
    "google-vit-large": ("Supervised", "NaturalScene"),
    "microsoft-swinv2-base": ("Supervised", "NaturalScene"),
    "microsoft-swinv2-large": ("Supervised", "NaturalScene"),
    "timm-deit3_base": ("Supervised", "NaturalScene"),
    "timm-deit3_large": ("Supervised", "NaturalScene"),
    "Sentinel2_SwinB_SI_RGB": ("Supervised", "RemoteSensingSat"),
    "Sentinel2_SwinB_MI_RGB": ("Supervised", "RemoteSensingSat"),
    "MTP_ViT_B_RVSA": ("Supervised", "RemoteSensing"),
    "MTP_ViT_L_RVSA": ("Supervised", "RemoteSensing"),
    "Aerial_SwinB_SI": ("Supervised", "RemoteSensingAerial"),
    "Aerial_SwinB_MI": ("Supervised", "RemoteSensingAerial"),
}

MODELS = list(MODEL_META)

CLS_DATASETS = ["AID", "HelloRS32", "Million_AID", "MLRSNetDataset",
                "NWPU-RESISC45", "UCMerced_LandUse"]

# the three checkpoints whose features were re-extracted after the
# weight-loading correction; every table that lists them must be regenerated
REPAIRED = ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]

GROUP_ORDER = ["SS-Disc(N)", "SS-Disc(RS)", "MIM(N)", "MIM(RS)",
               "MIM(RS-GFM)", "Sup(N)", "Sup(RS)", "Sup(RS-MTP)", "Sup(Aer)"]


def group_of(model, paradigm, domain):
    """Nine Paradigm x Domain groups, identical to X11 get_group()."""
    m = model.lower()
    if "gfm" in m:
        return "MIM(RS-GFM)"
    if "mtp" in m:
        return "Sup(RS-MTP)"
    if paradigm == "SS-Discriminative" and domain == "NaturalScene":
        return "SS-Disc(N)"
    if paradigm == "SS-Discriminative":
        return "SS-Disc(RS)"
    if paradigm == "MIM" and domain == "NaturalScene":
        return "MIM(N)"
    if paradigm == "MIM":
        return "MIM(RS)"
    if paradigm == "Supervised" and domain == "NaturalScene":
        return "Sup(N)"
    if paradigm == "Supervised" and domain == "RemoteSensingAerial":
        return "Sup(Aer)"
    if paradigm == "Supervised":
        return "Sup(RS)"
    return "Other"



# --------------------------------------------------------------------------
# model families (15, identical to 02_metric_recompute/r04_icc_typeii.family_of)
# --------------------------------------------------------------------------
FAMILY_RULES = [
    ("Aerial_SwinB", "Satlas-Aerial"),
    ("Sentinel2_SwinB", "Satlas-Sentinel2"),
    ("DINOv3", "DINOv3"),
    ("GFM", "GFM"),
    ("MTP", "MTP"),
    ("RSP", "RSP"),
    ("SatMAEPP", "SatMAEPP"),
    ("SelectiveMAE", "SelectiveMAE"),
    ("facebook-convnext", "ConvNeXt"),
    ("facebook-vit-mae", "MAE"),
    ("google-vit", "Supervised-ViT"),
    ("microsoft-beit", "BEiT"),
    ("microsoft-swinv2", "Swin-v2"),
    ("timm-deit3", "DeiT3"),
    ("timm-eva02", "EVA02"),
]


def family_of(model):
    for pre, fam in FAMILY_RULES:
        if model.startswith(pre):
            return fam
    return "UNKNOWN"


def group_of_model(model):
    return model_group(model)


def model_group(model):
    paradigm, domain = MODEL_META[model]
    return group_of(model, paradigm, domain)


# --------------------------------------------------------------------------
# io helpers
# --------------------------------------------------------------------------
def ensure_dir(path):
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)
    return path


def write_csv(path, rows, fieldnames=None):
    """Write a CSV with a UTF-8 BOM and CRLF line ends (project convention)."""
    ensure_dir(os.path.dirname(path))
    if not rows:
        raise ValueError("refusing to write an empty table: %s" % path)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\r\n",
                       quoting=csv.QUOTE_MINIMAL, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write("\ufeff" + buf.getvalue())
    log("  wrote %s (%d rows)" % (os.path.basename(path), len(rows)))
    return path


def write_text(path, text):
    ensure_dir(os.path.dirname(path))
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    log("  wrote %s (%d chars)" % (os.path.basename(path), len(text)))
    return path


def write_json(path, obj):
    ensure_dir(os.path.dirname(path))
    with io.open(path, "w", encoding="utf-8", newline="") as f:
        f.write(json.dumps(obj, indent=2, ensure_ascii=False))
    log("  wrote %s" % os.path.basename(path))


def sha1_12(path, chunk=1 << 20):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:12]


_LOG_PATH = [None]


def set_log(path):
    _LOG_PATH[0] = path


def log(msg):
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), msg)
    print(line, flush=True)
    if _LOG_PATH[0]:
        with io.open(_LOG_PATH[0], "a", encoding="utf-8") as f:
            f.write(line + "\n")


# --------------------------------------------------------------------------
# feature loading
# --------------------------------------------------------------------------
def resolve_feature(feat_dirs, model, dataset, suffix="_feat.npy"):
    """Return the first existing feature file, searched in priority order."""
    for d in feat_dirs:
        p = os.path.join(d, "%s_%s%s" % (model, dataset, suffix))
        if os.path.isfile(p):
            return p
    return None


def load_features(feat_dirs, model, dataset, dtype=np.float64, suffix="_feat.npy"):
    p = resolve_feature(feat_dirs, model, dataset, suffix)
    if p is None:
        return None, None
    X = np.load(p)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    return np.asarray(X, dtype=dtype), p


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------
def pca_metrics(X):
    """R1, R3, H_var, R_mean on the raw (un-normalised) feature matrix.

    z-score uses the population standard deviation, matching the archived
    pipeline (StandardScaler in sklearn also uses ddof=0).
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (X - mu) / sd
    # explained variance ratios from the eigenvalues of the covariance matrix
    cov = np.cov(Z, rowvar=False, ddof=1)
    ev = np.linalg.eigvalsh(cov)[::-1]
    ev = np.clip(ev, 0.0, None)
    v = ev / ev.sum()
    v = v[v > 0]
    return {
        "r1": float(v[0]),
        "R3": float(v[:3].sum()),
        "H_var": float(-np.sum(v * np.log(v))),
        "R_mean": float(np.linalg.norm(X, axis=1).mean()),
        "d_feat": int(X.shape[1]),
    }


def frechet_pair(ZA, ZB):
    """Squared Frechet between two already-standardised sample matrices."""
    muA = ZA.mean(axis=0)
    muB = ZB.mean(axis=0)
    SA = np.cov(ZA, rowvar=False, ddof=1)
    SB = np.cov(ZB, rowvar=False, ddof=1)
    w, V = np.linalg.eigh(SA)
    w = np.clip(w, 0.0, None)
    SAs = (V * np.sqrt(w)) @ V.T
    inner = SAs @ SB @ SAs
    wi, Vi = np.linalg.eigh(inner)
    wi = np.clip(wi, 0.0, None)
    M = (Vi * np.sqrt(wi)) @ Vi.T
    mean_term = float(np.sum((muA - muB) ** 2))
    cov_term = float(np.trace(SA) + np.trace(SB) - 2.0 * np.trace(M))
    return mean_term, cov_term


def standardise_pair(XA, XB):
    """Pooled per-dimension standardisation of the two datasets."""
    pooled = np.vstack([XA, XB])
    mu = pooled.mean(axis=0)
    sd = pooled.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (XA - mu) / sd, (XB - mu) / sd


def zscore(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd



def _hsic_centre(K):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def cka_hsic(Xa, Xb, n=2000, seed=0):
    """Linear-kernel CKA in the form used for the published tables.

    Protocol (02_metric_recompute/r00_common.cka, which produced the numbers in
    Table 7): raw features, a shared n=2000 subsample drawn once with a fixed
    seed, column centring, then CKA from the double-centred Gram matrices:

        Ka = H (A A^T) H,  Kb = H (B B^T) H
        CKA = <Ka, Kb>_F / (||Ka||_F ||Kb||_F)

    This differs from 06_Step1, which z-scores each model first. Verified
    against the archived matrices: DINOv3-B x DINOv3-L = 0.915,
    GFM x MTP-B = 0.187 on AID, MTP-B x MTP-L = 0.777.
    """
    m = min(len(Xa), len(Xb))
    if n and n > 0 and m > n:
        idx = np.random.default_rng(seed).choice(m, n, replace=False)
    else:
        idx = np.arange(m)
    A = np.asarray(Xa[idx], dtype=np.float64)
    B = np.asarray(Xb[idx], dtype=np.float64)
    A -= A.mean(axis=0, keepdims=True)
    B -= B.mean(axis=0, keepdims=True)
    Ka = _hsic_centre(A @ A.T)
    Kb = _hsic_centre(B @ B.T)
    den = np.sqrt((Ka * Ka).sum() * (Kb * Kb).sum())
    return float((Ka * Kb).sum() / den) if den > 0 else float("nan")


def linear_cka(X, Y, dtype=np.float64):
    """Linear CKA on centred matrices, matching 06_Step1 exactly.

    The archived implementation computes

        norm_x = ||X^T X||_F ** 2,  norm_y = ||Y^T Y||_F ** 2,
        cross  = ||X^T Y||_F ** 2,
        CKA    = cross / sqrt(norm_x * norm_y)

    i.e. every Frobenius norm enters squared, so the result is the usual
    ||X^T Y||^2 / (||X^T X|| ||Y^T Y||). Returning the unsquared ratio yields
    sqrt(CKA) instead, which inflates every value (0.487 instead of 0.237 on
    GFM-SwinB vs MTP-ViT-B for AID).
    """
    X = np.asarray(X, dtype=dtype)
    Y = np.asarray(Y, dtype=dtype)
    n = min(X.shape[0], Y.shape[0])
    X = X[:n] - X[:n].mean(axis=0, keepdims=True)
    Y = Y[:n] - Y[:n].mean(axis=0, keepdims=True)
    xx = X.T @ X
    yy = Y.T @ Y
    xy = X.T @ Y
    denom = np.linalg.norm(xx) * np.linalg.norm(yy)
    if denom <= 1e-30:
        return 0.0
    return float((np.linalg.norm(xy) ** 2) / denom)


# --------------------------------------------------------------------------
# SEP
# --------------------------------------------------------------------------
def sep_1d_fft(vec, K=10):
    dim = len(vec)
    if dim < 4:
        return np.ones(K) / K
    F = np.fft.fft(vec)
    energy = np.abs(F) ** 2
    energy = energy[: dim // 2 + 1]
    L = len(energy)
    idx = np.arange(L, dtype=float)
    max_idx = float(L - 1)
    if max_idx < 1.0:
        return np.ones(K) / K
    bins = np.logspace(np.log10(1.0), np.log10(max_idx + 1.0), K + 1)
    bins[0] = 0.0
    p = np.zeros(K)
    for k in range(K):
        mask = (idx >= bins[k]) & (idx < bins[k + 1])
        if mask.sum() > 0:
            p[k] = energy[mask].mean()
    total = p.sum()
    if total < 1e-12:
        return np.ones(K) / K
    return p / total


def sep_metrics(p, n_low=3):
    K = len(p)
    LC = float(p[:n_low].sum())
    ps = np.clip(p, 1e-12, 1.0)
    H = float(-np.sum(ps * np.log(ps)) / np.log(K))
    SD = float(np.sum(ps * np.log(ps * K)))
    return LC, H, SD


def sep_profile(X, K=10, n_low=3, max_samples=1000, seed=0):
    """Mean band profile over a seeded subsample, then LC / H_spec / SD.

    The archived script used an unseeded np.random.choice on max_samples,
    which is why the published SEP values are not bit-reproducible. A fixed
    seed is used here and written to the output table.
    """
    N = X.shape[0]
    if N > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, max_samples, replace=False)
        X = X[idx]
        N = max_samples
    P = np.zeros((N, K))
    for n in range(N):
        P[n] = sep_1d_fft(X[n], K=K)
    p = P.mean(axis=0)
    p = p / p.sum()
    LC, H, SD = sep_metrics(p, n_low=n_low)
    return {"LC": LC, "H_spec": H, "SD": SD, "N_samples": int(N),
            "K": K, "n_low": n_low, "seed": seed,
            "p_mean": [float(v) for v in p]}


# --------------------------------------------------------------------------
# labels (identical ordering to torchvision ImageFolder)
# --------------------------------------------------------------------------
def folder_labels(dataset_path):
    """Class-folder labels in ImageFolder order (sorted dirs, sorted files)."""
    from torchvision.datasets import ImageFolder
    ds = ImageFolder(root=dataset_path)
    return np.asarray(ds.targets), len(ds.classes)


def check_dataset_root(root, datasets):
    missing = [d for d in datasets if not os.path.isdir(os.path.join(root, d))]
    return missing


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------
def mean_std(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def summarise_by_group(rows, value_key, group_key="group"):
    out = {}
    for r in rows:
        g = r[group_key]
        out.setdefault(g, []).append(r[value_key])
    res = {}
    for g in GROUP_ORDER:
        if g not in out:
            continue
        m, s = mean_std(out[g])
        res[g] = {"n": len(out[g]), "mean": m, "sd": s}
    return res


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------

def _src_of(path, repaired_dir):
    a = os.path.abspath(path)
    b = os.path.abspath(repaired_dir)
    try:
        return "repaired" if os.path.commonpath([a, b]) == b else "archived"
    except ValueError:
        return "repaired" if a.startswith(b) else "archived"


def assert_repaired_fresh(feat_dirs, models, datasets):
    """Fail if any re-extracted checkpoint still resolves to the archived cache.

    Guarding here means every step inherits the check, including a single step
    launched by hand. Use --allow-stale to bypass it deliberately.
    """
    if not feat_dirs:
        return
    rep = feat_dirs[0]
    stale = []
    for m in models:
        if m not in REPAIRED:
            continue
        for d in datasets:
            p = resolve_feature(feat_dirs, m, d)
            if p is None or _src_of(p, rep) != "repaired":
                stale.append((m, d))
    if not stale:
        return
    print("[guard] %d cell(s) of the re-extracted checkpoints resolve to the "
          "ARCHIVED cache:" % len(stale))
    for m, d in stale[:20]:
        print("        %-24s %s" % (m, d))
    if len(stale) > 20:
        print("        ... and %d more" % (len(stale) - 20))
    print("[guard] a repaired checkpoint must not be represented by an archived "
          "file. Run: python 01_extraction_audit/B_reextract.py --resume")
    print("[guard] to proceed anyway (partial tables), pass --allow-stale")
    raise SystemExit(2)

def base_parser(description, default_out=None):
    """Shared CLI. Every path has a working default, so no argument is required."""
    import argparse
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", default=default_out or default_out_dir(),
                   help="output directory (default: <repo>/03_pipeline_rebuild_out)")
    p.add_argument("--feat-dirs", default=None,
                   help="comma-separated feature directories, highest priority "
                        "first; default: repaired cache then archive")
    p.add_argument("--dataset-root", default=None,
                   help="root holding the six image-level dataset folders "
                        "(default: Config().DATASET_DIR)")
    p.add_argument("--models", default=None,
                   help="comma-separated model subset (default: all 32)")
    p.add_argument("--datasets", default=None,
                   help="comma-separated dataset subset (default: all 6)")
    p.add_argument("--allow-stale", action="store_true",
                   help="proceed even if a re-extracted checkpoint resolves to "
                        "the archived feature cache")
    return p


def resolve_common(args):
    feat_dirs = None
    if args.feat_dirs:
        feat_dirs = [d.strip() for d in args.feat_dirs.split(",") if d.strip()]
    else:
        feat_dirs = default_feature_dirs()
    models = [m.strip() for m in args.models.split(",")] if args.models else MODELS
    datasets = ([d.strip() for d in args.datasets.split(",")]
                if args.datasets else CLS_DATASETS)
    unknown = [m for m in models if m not in MODEL_META]
    if unknown:
        raise SystemExit("unknown model(s): %s" % unknown)
    if not getattr(args, "allow_stale", False):
        assert_repaired_fresh(feat_dirs, models, datasets)
    return feat_dirs, models, datasets


# --------------------------------------------------------------------------
# paths: derived from the repository's own utils/config.py, then env overrides
# --------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def paths():
    """Resolve every path once. Environment overrides, then Config, then guess.

    Environment variables (all optional):
        R13_OUT           output directory
        R13_DATASET_DIR   root of the six image-level datasets
        R13_ARCHIVE       archived feature cache
        R13_REPAIRED      repaired feature cache
    """
    cfg = {}
    PROJECT_ROOT = os.path.dirname(REPO)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    try:
        from utils.config import Config
        c = Config()
        res = str(c.RESULT_DIR).rstrip("/\\")
        cfg = {
            "RESULT_DIR": res,
            "DATASET_DIR": str(c.DATASET_DIR).rstrip("/\\"),
            "ARCHIVE": str(c.vfm_feature_cache_dir_cls).rstrip("/\\"),
            "REPAIRED": str(c.vfm_feature_cache_dir_cls).rstrip("/\\") + "_repaired",
            "MS": str(getattr(c, "vfm_feature_cache_dir_cls_ms",
                              os.path.join(res, "cache",
                                           "00_Step1_VFM_classification_extraction_features_ms"))).rstrip("/\\"),
        }
    except Exception as exc:                      # noqa: BLE001
        print("[common] utils/config.py unavailable (%s: %s), falling back to env"
              % (type(exc).__name__, exc))

    env = {
        "OUT": os.environ.get("R13_OUT"),
        "DATASET_DIR": os.environ.get("R13_DATASET_DIR"),
        "ARCHIVE": os.environ.get("R13_ARCHIVE"),
        "REPAIRED": os.environ.get("R13_REPAIRED"),
    }
    out = {
        "OUT": env["OUT"] or os.path.join(REPO, "03_pipeline_rebuild_out"),
        "DATASET_DIR": env["DATASET_DIR"] or cfg.get("DATASET_DIR", ""),
        "ARCHIVE": env["ARCHIVE"] or cfg.get("ARCHIVE", ""),
        "MS": cfg.get("MS", ""),
        "REPAIRED": env["REPAIRED"] or cfg.get("REPAIRED", ""),
    }
    # Config hard-codes one drive letter. When the cache sits on another volume
    # (the same repository is used on more than one machine), retry the same
    # tail on the common data drives before declaring the path missing.
    for key in ("ARCHIVE", "REPAIRED", "MS", "DATASET_DIR"):
        v = out.get(key)
        if not v or os.path.isdir(v):
            continue
        tail = v.replace("\\", "/")
        i = tail.find(":/")
        if i < 0:
            continue
        tail = tail[i + 2:]
        for drive in ("G:", "E:", "D:", "F:", "C:"):
            cand = drive + "/" + tail
            if os.path.isdir(cand):
                out[key] = cand
                break
    return out


def default_feature_dirs():
    """Repaired cache first, archived cache second."""
    p = paths()
    return [p["REPAIRED"], p["ARCHIVE"]]


def default_out_dir():
    return paths()["OUT"]


def default_dataset_root():
    return paths()["DATASET_DIR"]


def default_ms_root():
    return paths()["MS"]


def preflight(need=("ARCHIVE", "REPAIRED", "DATASET_DIR")):
    """Print OK/MISS for every path and return 0 or 2."""
    p = paths()
    rc = 0
    print("=" * 72)
    print("03_pipeline_rebuild preflight")
    print("=" * 72)
    for k in ("OUT", "DATASET_DIR", "ARCHIVE", "REPAIRED", "MS"):
        v = p.get(k, "")
        ok = os.path.isdir(v) if v else False
        if k == "OUT":
            ok = True
        mark = "OK  " if ok else "MISS"
        if k in need and not ok:
            rc = 2
        print("  [%s] %-12s %s" % (mark, k, v if v else "<unset>"))
    rep = p.get("REPAIRED", "")
    if os.path.isdir(rep):
        n = len([f for f in os.listdir(rep) if f.endswith("_feat.npy")])
        print("  [%s] repaired cells: %d / 18" % ("OK  " if n >= 18 else "MISS", n))
        if n < 18:
            rc = 2
            print("       run: python 01_extraction_audit/B_reextract.py --resume")
    print("-" * 72)
    print("  R13_OUT / R13_DATASET_DIR / R13_ARCHIVE / R13_REPAIRED override")
    print("=" * 72)
    return rc


if __name__ == "__main__":
    sys.exit(preflight())

