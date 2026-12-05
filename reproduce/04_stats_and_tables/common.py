# -*- coding: utf-8 -*-
"""Shared base for the 04_stats_and_tables package.

Purpose
-------
The 2026-11-15 external review asked for four things that the earlier rounds
did not deliver:

  1. one frozen "corrected feature release" with an explicit provenance record,
     so that no table can silently mix two extraction versions;
  2. statistics that model the repeated measurement of one backbone on six
     datasets (family > model > dataset), and variance shares that are reported
     as descriptive rather than ranked;
  3. Fr\'echet robustness under a shared standardisation and under equal sample
     size, plus an explicit statement of coverage;
  4. a model-level association table that actually supports (or refutes) the
     claim that no single geometric descriptor reproduces the downstream
     ordering.

Everything here is metric-compatible with `03_pipeline_rebuild/common.py`, which
in turn reproduces the archived pipeline bit for bit.  This module adds the
release bookkeeping and the statistical helpers used by the s* scripts.

Run `python common.py` for a self-check that prints OK/MISS per requirement.
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.environ.get("R15_BASE_DIR") or os.path.join(
    os.path.dirname(HERE), "03_pipeline_rebuild")

# load 03_pipeline_rebuild/common.py under a private module name: a bare
# `import common` would resolve to this file, because the script directory
# comes first on sys.path.
import importlib.util as _ilu  # noqa: E402

_spec = _ilu.spec_from_file_location(
    "_r13_common", os.path.join(BASE_DIR, "common.py"))
if not os.path.isfile(os.path.join(BASE_DIR, "common.py")):
    print("=" * 74)
    print("04_stats_and_tables needs the previous package next to it:")
    print("  expected", os.path.join(BASE_DIR, "common.py"))
    print("Copy the folder 03_pipeline_rebuild/ beside 04_stats_and_tables/, or set")
    print("  R15_BASE_DIR=D:/01_PythonProject/.../03_pipeline_rebuild")
    print("=" * 74)
    raise SystemExit(1)
base = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(base)

# re-export the frozen definitions so downstream scripts import one module
MODELS = base.MODELS
MODEL_META = base.MODEL_META
CLS_DATASETS = base.CLS_DATASETS
REPAIRED = base.REPAIRED
GROUP_ORDER = base.GROUP_ORDER
group_of = base.group_of
family_of = base.family_of
model_group = base.model_group
pca_metrics = base.pca_metrics
frechet_pair = base.frechet_pair
standardise_pair = base.standardise_pair
zscore = base.zscore
cka_hsic = base.cka_hsic
sep_metrics = base.sep_metrics
write_csv = base.write_csv
write_text = base.write_text
write_json = base.write_json
log = base.log
sha1_12 = base.sha1_12
ensure_dir = base.ensure_dir

# --------------------------------------------------------------------------
# data roots:  the same data tree is mounted at different drive letters on
# different machines.  The search is driven by the environment first, then by a
# list of drive letters, so a new machine needs no edit here.
# --------------------------------------------------------------------------
def _candidates(env, tail, drives=("G:", "E:", "D:", "F:", "C:")):
    out = []
    v = os.environ.get(env)
    if v:
        out.append(v)
    for d in drives:
        out.append(d + "/" + tail)
    return out


DATA_ROOT = None
CACHE = None
for _r in _candidates("R15_DATA_ROOT",
                      "02_PaperData/20251102_MLLMGeneralizationEvaluation"):
    if os.path.isdir(os.path.join(_r, "00_Result", "cache")):
        DATA_ROOT = _r.replace("\\", "/").rstrip("/")
        CACHE = os.path.join(DATA_ROOT, "00_Result", "cache")
        break
if CACHE is None:
    # the cache is only needed by s0/s1/s7 and by the object-level steps; the
    # statistics steps run from the derived products alone.  Do not abort.
    for _r in _candidates("R15_DATA_ROOT",
                          "02_PaperData/20251102_MLLMGeneralizationEvaluation"):
        if os.path.isdir(_r):
            DATA_ROOT = _r.replace("\\", "/").rstrip("/")
            CACHE = os.path.join(DATA_ROOT, "00_Result", "cache")
            break

FEAT_REPAIRED = os.path.join(CACHE, "00_Step1_VFM_classification_extraction_features_repaired") \
    if CACHE else ""
FEAT_ARCHIVED = os.path.join(CACHE, "00_Step1_VFM_classification_extraction_features") \
    if CACHE else ""
FEAT_DIRS = [FEAT_REPAIRED, FEAT_ARCHIVED]

FEAT_DET = os.path.join(CACHE, "00_Step1_VFM_detection_extraction_features") \
    if CACHE else ""

OUT = os.environ.get("R15_OUT") or os.path.join(
    os.path.dirname(HERE), "04_stats_and_tables_out")
OUT = OUT.replace("\\", "/")
ensure_dir(OUT)
base.set_log(os.path.join(OUT, "run_log.txt"))

# --------------------------------------------------------------------------
# products of the frozen recomputation (authoritative release) and the
# manuscript-side tables.  Both are located per file, because a machine may
# carry some of them and not others.
# --------------------------------------------------------------------------
_CODE_PARENT = os.path.dirname(HERE).replace("\\", "/")

PREV_DIRS = []
for _p in (os.environ.get("R15_PREV"),
           os.path.join(_CODE_PARENT, "03_pipeline_rebuild_out"),
           os.path.join(_CODE_PARENT, "revision_out"),
           (os.path.join(DATA_ROOT, "00_Result", "03_pipeline_rebuild_out")
            if DATA_ROOT else None),
           (os.path.join(DATA_ROOT, "00_Result", "tables") if DATA_ROOT else None)):
    if _p:
        PREV_DIRS.append(_p.replace("\\", "/"))

#: the tables were moved out of the manuscript folder to
#: <data root>/00_Result/tables, so every drive is probed explicitly: on the
#: machine that carries the feature cache DATA_ROOT may be G: while the tables
#: live on E:.
_TABLE_TAIL = "02_PaperData/20251102_MLLMGeneralizationEvaluation/00_Result/tables"
_MANUSCRIPT = ("F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析"
               "/08_Manuscript_latex_ISPRS")

TABLE_DIRS = []
for _p in ([os.environ.get("R15_TABLES"),
            os.environ.get("R21_TABLES")]
           + ["%s/%s" % (d, _TABLE_TAIL) for d in ("E:", "D:", "G:", "F:", "C:")]
           + [_MANUSCRIPT + "/supporting_materials/tables",
              (os.path.join(DATA_ROOT, "00_Result", "tables") if DATA_ROOT else None),
              os.path.join(_CODE_PARENT, "tables"),
              os.path.join(_CODE_PARENT, "supporting_materials", "tables")]):
    if _p and _p.replace("\\", "/") not in TABLE_DIRS:
        TABLE_DIRS.append(_p.replace("\\", "/"))

# --------------------------------------------------------------------------
# the manuscript folder itself (the .tex files), probed on its own because it
# no longer necessarily contains the tables
# --------------------------------------------------------------------------
MSCRIPTS = next(
    (d for d in (os.environ.get("R21_MSCRIPTS"),
                 _MANUSCRIPT,
                 os.path.join(_CODE_PARENT, "08_Manuscript_latex_ISPRS"),
                 os.path.join(_CODE_PARENT, "manuscript"))
     if d and os.path.isdir(d)),
    os.environ.get("R21_MSCRIPTS") or _MANUSCRIPT)

#: kept for backward compatibility; the first existing directory wins
PREV = next((d for d in PREV_DIRS if os.path.isdir(d)), PREV_DIRS[0])
PAPER_TABLES = next((d for d in TABLE_DIRS if os.path.isdir(d)),
                    TABLE_DIRS[0] if TABLE_DIRS else "")
#: the manuscript folder; deliberately not derived from PAPER_TABLES, which
#: now usually points at <data root>/00_Result/tables
PAPER = MSCRIPTS


def prev_path(name):
    """First existing copy of a derived product, or the preferred path."""
    for d in PREV_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return os.path.join(PREV_DIRS[0], name)


def table_path(name):
    """First existing copy of a manuscript-side table."""
    for d in TABLE_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    return os.path.join(TABLE_DIRS[0], name) if TABLE_DIRS else name


def search_report():
    """Human-readable statement of what was found where."""
    lines = ["data root      : %s" % (DATA_ROOT or "<not found>"),
             "feature cache  : %s %s" % (CACHE or "-",
                                         "OK" if CACHE and os.path.isdir(CACHE) else "MISS"),
             "output dir     : %s" % OUT]
    lines.append("derived search :")
    for d in PREV_DIRS:
        lines.append("  %-6s %s" % ("OK" if os.path.isdir(d) else "MISS", d))
    lines.append("table search   :")
    for d in TABLE_DIRS:
        lines.append("  %-6s %s" % ("OK" if os.path.isdir(d) else "MISS", d))
    return "\n".join(lines)


class SkipStep(Exception):
    """Raised when a step cannot run on this machine; handled as SKIP."""


def read_csv_rows(path):
    """Read a CSV written by ``write_csv`` back into a list of dicts of str."""
    import csv
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def run_step(main_fn):
    """Run one step, turning a missing input into a SKIP instead of a crash.

    Exit codes: 0 done, 0 skipped (the reason is printed and logged), 1 error.
    """
    import traceback
    sid = os.path.basename(sys.argv[0])
    try:
        main_fn()
        return 0
    except SkipStep as exc:
        print("\n[SKIP] %s" % sid)
        for line in str(exc).splitlines():
            print("       " + line)
        try:
            log("SKIP %s: %s" % (sid, str(exc).replace("\n", " | ")))
        except Exception:                                  # noqa: BLE001
            pass
        marker = os.path.join(OUT, "_skipped.txt")
        try:
            with open(marker, "a", encoding="utf-8") as f:
                f.write("%s\t%s\n" % (sid, str(exc).replace("\n", " | ")))
        except OSError:
            pass
        return 0
    except Exception:                                      # noqa: BLE001
        print("\n[ERROR] %s" % sid)
        traceback.print_exc()
        return 1

# --------------------------------------------------------------------------
# the corrected feature release
# --------------------------------------------------------------------------
#: the 18 model x dataset cells that were re-extracted after the weight-loading
#: defect (GFM built as Swin-T and loaded with strict=False; the two MTP
#: checkpoints never called init_weights and ran with drop_path_rate=0.3).
CORRECTED_CELLS = [(m, d) for m in REPAIRED for d in CLS_DATASETS]


def resolve(model, dataset):
    """Return (path, source) where source is 'repaired' or 'archived'."""
    for d, src in ((FEAT_REPAIRED, "repaired"), (FEAT_ARCHIVED, "archived")):
        p = os.path.join(d, "%s_%s_feat.npy" % (model, dataset))
        if os.path.isfile(p):
            return p, src
    return None, None


def load(model, dataset, dtype=np.float32):
    p, src = resolve(model, dataset)
    if p is None:
        raise SystemExit("MISSING %s / %s" % (model, dataset))
    X = np.load(p)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    return np.ascontiguousarray(X, dtype=dtype), src, p


def release_status():
    """Report which of the 18 corrected cells are present on this machine."""
    rows = []
    for m, d in CORRECTED_CELLS:
        p, src = resolve(m, d)
        rows.append({
            "model": m, "dataset": d,
            "resolved": bool(p),
            "corrected": src == "repaired",
            "source": src or "missing",
            "path": p or "",
            "n": int(np.load(p, mmap_mode="r").shape[0]) if p else "",
            "d_feat": int(np.load(p, mmap_mode="r").shape[1]) if p else "",
            "sha1_12": sha1_12(p) if p else "",
        })
    return rows


def corrected_models():
    """Models whose six image-level feature matrices are all corrected."""
    ok = []
    for m in REPAIRED:
        if all(resolve(m, d)[1] == "repaired" for d in CLS_DATASETS):
            ok.append(m)
    return ok


# --------------------------------------------------------------------------
# statistics helpers (no statsmodels on this machine)
# --------------------------------------------------------------------------
def rankdata(a):
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    ranks[order] = np.arange(1, len(a) + 1, dtype=float)
    # average ties
    sa = a[order]
    i = 0
    while i < len(sa):
        j = i
        while j + 1 < len(sa) and sa[j + 1] == sa[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


def kendall(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    conc = disc = 0
    for i in range(n - 1):
        dx = np.sign(x[i + 1:] - x[i])
        dy = np.sign(y[i + 1:] - y[i])
        conc += int(np.sum(dx * dy > 0))
        disc += int(np.sum(dx * dy < 0))
    tot = n * (n - 1) / 2.0
    return float((conc - disc) / tot) if tot else float("nan")


def perm_p_spearman(x, y, n_perm=10000, seed=0):
    r0 = spearman(x, y)
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    cnt = 0
    for _ in range(n_perm):
        if abs(spearman(x, rng.permutation(y))) >= abs(r0) - 1e-15:
            cnt += 1
    return r0, (cnt + 1) / (n_perm + 1)


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1]):
        i = n - rank
        val = min(prev, p[idx] * n / i)
        q[idx] = val
        prev = val
    return q


def family_bootstrap_spearman(x, y, families, n_boot=5000, seed=0, min_n=6):
    """Resample model families, recompute Spearman; return CI and valid draws."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    families = np.asarray(families)
    uniq = list(dict.fromkeys(families.tolist()))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(uniq), len(uniq), replace=True)
        idx = np.concatenate([
            np.flatnonzero(families == uniq[k]) for k in pick])
        if len(idx) < min_n:
            continue
        if np.unique(x[idx]).size < 3 or np.unique(y[idx]).size < 3:
            continue
        r = spearman(x[idx], y[idx])
        if np.isfinite(r):
            vals.append(r)
    if len(vals) < 50:
        return float("nan"), float("nan"), len(vals)
    return (float(np.percentile(vals, 2.5)),
            float(np.percentile(vals, 97.5)), len(vals))


def icc_nested(values, family, model, dataset):
    """Two-stage moment estimator for family > model > dataset.

    Stage 1: within each model, the six dataset rows give sigma2_dataset and a
    model-specific mean.  Stage 2: the model means are decomposed into a family
    component and a model-within-family component.  Returns variance components
    and the three ICCs.  This matches 03_pipeline_rebuild/step7_statistics.py.
    """
    values = np.asarray(values, dtype=float)
    family = np.asarray(family)
    model = np.asarray(model)
    dataset = np.asarray(dataset)

    # stage 1: dataset variance pooled within model (balanced by construction)
    ss_within = 0.0
    dof_within = 0
    model_means, model_family = [], []
    for m in dict.fromkeys(model.tolist()):
        v = values[model == m]
        if len(v) < 2:
            continue
        ss_within += float(((v - v.mean()) ** 2).sum())
        dof_within += len(v) - 1
        model_means.append(v.mean())
        model_family.append(family[model == m][0])
    model_means = np.asarray(model_means)
    model_family = np.asarray(model_family)
    s2_ds = ss_within / dof_within if dof_within else 0.0
    n_ds = values.size / max(len(model_means), 1)

    # stage 2: model means -> family + model-within-family
    grand = model_means.mean()
    fams = list(dict.fromkeys(model_family.tolist()))
    ss_between_fam = 0.0
    dof_between_fam = 0
    ss_model_in_fam = 0.0
    dof_model_in_fam = 0
    for f in fams:
        v = model_means[model_family == f]
        if len(v) == 0:
            continue
        ss_between_fam += len(v) * (v.mean() - grand) ** 2
        dof_between_fam += 1
        if len(v) > 1:
            ss_model_in_fam += float(((v - v.mean()) ** 2).sum())
            dof_model_in_fam += len(v) - 1
    dof_between_fam = max(dof_between_fam - 1, 1)
    ms_fam = ss_between_fam / dof_between_fam
    ms_model = ss_model_in_fam / dof_model_in_fam if dof_model_in_fam else 0.0

    n_bar = _harmonic_mean([int((model == m).sum()) for m in dict.fromkeys(model.tolist())])
    s2_model = max((ms_model - s2_ds / max(n_bar, 1)), 0.0)
    s2_family = max((ms_fam - ms_model) / max(n_bar, 1), 0.0)
    tot = s2_family + s2_model + s2_ds
    if tot <= 0:
        return dict(var_family=0.0, var_model=0.0, var_dataset=0.0,
                    icc_family=float("nan"), icc_model=float("nan"),
                    icc_family_plus_model=float("nan"))
    return dict(var_family=s2_family, var_model=s2_model, var_dataset=s2_ds,
                icc_family=s2_family / tot,
                icc_model=s2_model / tot,
                icc_family_plus_model=(s2_family + s2_model) / tot)


def _harmonic_mean(ns):
    ns = [n for n in ns if n > 0]
    return len(ns) / sum(1.0 / n for n in ns) if ns else 1.0


def design_matrix(rows, terms, reference):
    """Sum-to-zero-free dummy design with an explicit reference level."""
    cols, names = [], []
    for t in terms:
        levels = sorted({r[t] for r in rows})
        ref = reference.get(t, levels[0])
        for lv in levels:
            if lv == ref:
                continue
            cols.append(np.array([1.0 if r[t] == lv else 0.0 for r in rows]))
            names.append("%s[%s]" % (t, lv))
    return np.column_stack(cols) if cols else np.zeros((len(rows), 0)), names


def type2_ss(rows, y, terms, reference):
    """Type-II sums of squares by nested model comparison.

    SS(term) = SS(reduced without term) - SS(full).  Shares are partial sums of
    squares of the total and are explicitly NOT additive.
    """
    y = np.asarray(y, dtype=float)
    X, names = design_matrix(rows, terms, reference)

    def ss_of(cols):
        if cols.shape[1] == 0:
            resid = y - y.mean()
        else:
            beta, *_ = np.linalg.lstsq(cols, y, rcond=None)
            resid = y - cols @ beta
        return float((resid ** 2).sum())

    ss_full = ss_of(X)
    ss_total = float(((y - y.mean()) ** 2).sum())
    out = {}
    for t in terms:
        keep = [i for i, n in enumerate(names) if not n.startswith(t + "[")]
        ss_red = ss_of(X[:, keep])
        out[t] = max(ss_red - ss_full, 0.0)
    return out, ss_total, ss_full


# --------------------------------------------------------------------------
# self-check
# --------------------------------------------------------------------------
def _selfcheck():
    ok = True
    print("data root      :", DATA_ROOT)
    print("repaired dir   :", FEAT_REPAIRED, os.path.isdir(FEAT_REPAIRED))
    print("archived dir   :", FEAT_ARCHIVED, os.path.isdir(FEAT_ARCHIVED))
    print("prev products  :", PREV, os.path.isdir(PREV))
    print("paper tables   :", PAPER_TABLES, os.path.isdir(PAPER_TABLES))
    present = [r for r in release_status() if r["corrected"]]
    print("corrected cells present: %d / %d" % (len(present), len(CORRECTED_CELLS)))
    print("models with all six corrected:", corrected_models())
    for m, d in [("GFM_SwinB", "AID"), ("MTP_ViT_B_RVSA", "AID")]:
        X, src, p = load(m, d)
        mt = pca_metrics(X.astype(np.float64))
        print("  %-16s %-10s %-8s R3=%.4f" % (m, d, src, mt["R3"]))
        ok = ok and src == "repaired"
    print("SELFCHECK", "OK" if ok else "MISS")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(_selfcheck())
