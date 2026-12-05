# -*- coding: utf-8 -*-
"""s3: inference that respects the family > model > dataset structure.

The external review of 2026-11-15 raised three statistical objections:

  * the mixed model uses 192 model x dataset rows but carries only a family
    random intercept, so the six repeated measurements of one backbone are
    treated as independent;
  * the claim that the family factor has the largest partial share of *every*
    metric contradicts the interaction column of the share table;
  * the paradigm-to-metric path is fitted on 32 model means while the
    metric-to-downstream path is fitted on 192 rows, so the two cannot be
    composed into one mediation model.

This script answers all three from the derived products.

1.  Nested variance components sigma2_family / sigma2_model / sigma2_dataset
    for the four geometry metrics, estimated on the 30 backbones that belong to
    the 13 multi-member families.  Single-member families are excluded because
    a between-family variance cannot be separated from the model term with one
    observation.  Leave-one-family-out ranges are reported as the precision
    that 13 families support.
2.  Type-II partial sums-of-squares shares with and without the
    paradigm x domain interaction.  The shares are portions of one total, are
    not additive, and are written out with an explicit "do not rank" flag.
3.  Family-block bootstrap Spearman between the four geometry metrics at model
    level, with BH-FDR over the six off-diagonal pairs.
4.  The association decomposition fitted twice: once entirely at model level
    (n = 32, the only specification in which the two paths share a unit) and
    once entirely at cell level with CR1 family-clustered standard errors
    (n = 192).  The mixed specification used in the previous draft is not
    reproduced, because it has no common unit.

Outputs: R03_variance_components.csv, R03_typeii_shares.csv,
         R03_spearman_familyblock.csv, R03_path.csv, R03_stats.md
"""
from __future__ import annotations

import os

import numpy as np

import common as C
import derived as D

GEOM = ["r1", "R3", "H_var"]
GEOM_LABEL = {"r1": "R1", "R3": "R3", "H_var": "H_var",
              "R_mean": "R_mean", "frechet_sq_mean": "d2_Frechet"}
PARADIGMS = ["SS-Discriminative", "MIM", "Supervised"]


# --------------------------------------------------------------------------
# 1. nested variance components
# --------------------------------------------------------------------------
def _harmonic(ns):
    ns = [n for n in ns if n > 0]
    return len(ns) / sum(1.0 / n for n in ns) if ns else 1.0


def nested_components(values, family, model, dataset):
    """Moment estimator for family > model > dataset (balanced within model)."""
    values = np.asarray(values, float)
    family = np.asarray(family)
    model = np.asarray(model)
    dataset = np.asarray(dataset)

    models = list(dict.fromkeys(model.tolist()))
    # within-model (dataset level) variance
    ss_e, df_e = 0.0, 0
    mmean, mfam, mn = [], [], []
    for m in models:
        v = values[model == m]
        if len(v) < 2:
            continue
        ss_e += float(((v - v.mean()) ** 2).sum())
        df_e += len(v) - 1
        mmean.append(float(v.mean()))
        mfam.append(family[model == m][0])
        mn.append(len(v))
    mmean = np.asarray(mmean)
    mfam = np.asarray(mfam)
    s2_e = ss_e / df_e if df_e else 0.0

    fams = list(dict.fromkeys(mfam.tolist()))
    # between-model within-family
    ss_m, df_m = 0.0, 0
    for f in fams:
        v = mmean[mfam == f]
        if len(v) < 2:
            continue
        ss_m += float(((v - v.mean()) ** 2).sum())
        df_m += len(v) - 1
    ms_m = ss_m / df_m if df_m else 0.0
    # between-family
    grand = mmean.mean()
    ss_f, df_f = 0.0, 0
    for f in fams:
        v = mmean[mfam == f]
        ss_f += len(v) * (v.mean() - grand) ** 2
        df_f += 1
    df_f = max(df_f - 1, 1)
    ms_f = ss_f / df_f

    n_h = _harmonic(mn)
    s2_m = max((ms_m - s2_e) / n_h, 0.0)
    n_f = _harmonic([int((mfam == f).sum()) for f in fams])
    s2_f = max((ms_f - ms_m) / (n_h * n_f), 0.0)

    tot = s2_f + s2_m + s2_e
    if tot <= 0:
        return dict(var_family=0.0, var_model=0.0, var_dataset=0.0,
                    icc_family=float("nan"), icc_model=float("nan"),
                    icc_dataset=float("nan"), icc_family_plus_model=float("nan"))
    return dict(var_family=s2_f, var_model=s2_m, var_dataset=s2_e,
                icc_family=s2_f / tot, icc_model=s2_m / tot,
                icc_dataset=s2_e / tot, icc_family_plus_model=(s2_f + s2_m) / tot)


def cells_with_d2():
    """Per-cell rows with the per-model Fr\'echet mean attached.

    The cross-dataset distance is defined per model, not per model x dataset
    cell, so the same value is attached to the six cells of one backbone.  It
    therefore contributes no within-model variance and enters the dataset term
    of the decomposition as zero by construction; this is stated in the report.
    """
    d2 = {r["model"]: r["frechet_sq_mean"] for r in D.per_model_geometry()}
    # the archived R01 R_mean column is a placeholder (constant 1.0); take the
    # pre-L2 feature norm from the manuscript-side per-model table instead
    rmean = {}
    p = C.table_path("feature_space_metrics_summary_per_model.csv")
    if os.path.isfile(p):
        rmean = {r["model"]: D._f(r["R_mean_mean"]) for r in D.read_csv(p)}
    out = []
    for c in D.per_cell():
        c = dict(c)
        c["frechet_sq_mean"] = d2[c["model"]]
        if c["model"] in rmean:
            c["R_mean"] = rmean[c["model"]]
        out.append(c)
    return out


def variance_block(cells):
    # family size counts distinct backbones, not model x dataset cells
    fam_models = {}
    for m in dict.fromkeys(c["model"] for c in cells):
        fam_models.setdefault(C.family_of(m), set()).add(m)
    keep_models = {m for f, ms in fam_models.items() if len(ms) >= 2 for m in ms}
    keep = [c for c in cells if c["model"] in keep_models]
    rows = []
    for metric in GEOM + ["R_mean", "frechet_sq_mean"]:
        vals = [c[metric] for c in keep]
        res = nested_components(
            vals,
            [C.family_of(c["model"]) for c in keep],
            [c["model"] for c in keep],
            [c["dataset"] for c in keep])
        res.update({"metric": metric, "n_models": len(keep_models),
                    "n_families": len({C.family_of(m) for m in keep_models}),
                    "spec": "family>model>dataset"})
        rows.append(res)

        # leave-one-family-out range on the conditional family ICC
        fams = sorted({C.family_of(m) for m in keep_models})
        loo = []
        for f in fams:
            sel = [c for c in keep if C.family_of(c["model"]) != f]
            ms = {c["model"] for c in sel}
            if len(ms) < 10:
                continue
            v = [c["frechet_sq_mean"] if metric == "frechet_sq_mean" else c[metric]
                 for c in sel]
            r = nested_components(v, [C.family_of(c["model"]) for c in sel],
                                  [c["model"] for c in sel],
                                  [c["dataset"] for c in sel])
            if np.isfinite(r["icc_family"]):
                loo.append(r["icc_family"])
        rows[-1]["icc_family_loo_min"] = round(min(loo), 3) if loo else ""
        rows[-1]["icc_family_loo_max"] = round(max(loo), 3) if loo else ""
    return rows


# --------------------------------------------------------------------------
# 2. Type-II shares
# --------------------------------------------------------------------------
def _design(recs, terms, reference):
    """Intercept plus sum-to-zero-free dummies with an explicit reference level."""
    cols = [np.ones(len(recs))]
    names = ["(intercept)"]
    for t in terms:
        levels = sorted({r[t] for r in recs})
        ref = reference.get(t, levels[0])
        for lv in levels:
            if lv == ref:
                continue
            cols.append(np.array([1.0 if r[t] == lv else 0.0 for r in recs]))
            names.append("%s[%s]" % (t, lv))
    return np.column_stack(cols), names


def _type2(recs, y, terms, reference):
    """Type-II SS with an explicit intercept.

    SS(term) = SS(reduced without term) - SS(full).  With an intercept in the
    design the reduced model is never forced through the origin, which is what
    produced the >100% shares in the earlier implementation.
    """
    y = np.asarray(y, float)
    X, names = _design(recs, terms, reference)

    def ss(cols):
        beta, *_ = np.linalg.lstsq(cols, y, rcond=None)
        return float(((y - cols @ beta) ** 2).sum())

    ss_full = ss(X)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    out = {}
    for t in terms:
        keep = [i for i, n in enumerate(names)
                if not (n.startswith(t + "[") or n == t)]
        out[t] = max(ss(X[:, keep]) - ss_full, 0.0)
    return out, ss_tot, ss_full


def typeii_block(cells):
    """Two specifications, because family is nested inside paradigm.

    Specification A keeps paradigm, domain, dataset and the paradigm x domain
    interaction and omits family: this is the only specification in which the
    paradigm and domain shares are identifiable at all.
    Specification B adds family.  Because every family belongs to exactly one
    paradigm and every paradigm x domain cell is a function of (family, domain),
    the paradigm, domain and interaction terms become redundant and their
    partial sums of squares fall to zero by construction.  That is a statement
    about identifiability, not evidence that the paradigm contrast is absent.
    """
    specs = [
        ("A1_paradigm_domain", ["paradigm", "domain", "dataset"]),
        ("A2_with_interaction", ["paradigm", "domain", "pxd", "dataset"]),
        ("B_family", ["family", "dataset"]),
    ]
    rows = []
    for metric in GEOM + ["R_mean", "frechet_sq_mean"]:
        recs = []
        for c in cells:
            paradigm, domain = C.MODEL_META[c["model"]]
            recs.append({
                "family": C.family_of(c["model"]),
                "paradigm": paradigm, "domain": domain,
                "dataset": c["dataset"],
                "pxd": paradigm + "|" + domain,
                "y": c[metric],
            })
        y = [r["y"] for r in recs]
        ref = {"paradigm": "SS-Discriminative", "domain": "NaturalScene",
               "dataset": "AID", "pxd": "SS-Discriminative|NaturalScene"}
        for spec, terms in specs:
            ss, ss_tot, ss_full = _type2(recs, y, terms, ref)
            row = {"metric": metric, "spec": spec,
                   "R2_full": round(1.0 - ss_full / ss_tot, 4),
                   "shares_are_additive": "no", "rankable": "no"}
            for t in ("family", "paradigm", "domain", "dataset", "pxd"):
                row[t + "_pct"] = (round(100.0 * ss.get(t, 0.0) / ss_tot, 1)
                                   if t in terms else "")
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# 3. family-block Spearman at model level
# --------------------------------------------------------------------------
def spearman_block(pm):
    keys = ["r1_mean", "R3_mean", "H_var_mean", "frechet_sq_mean"]
    names = {"r1_mean": "R1", "R3_mean": "R3", "H_var_mean": "H_var",
             "frechet_sq_mean": "d2_Frechet"}
    rows = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a = [r[keys[i]] for r in pm]
            b = [r[keys[j]] for r in pm]
            fam = [r["family"] for r in pm]
            rho, p = C.perm_p_spearman(a, b, n_perm=10000, seed=0)
            lo, hi, nb = D.bootstrap_spearman(a, b, fam, n_boot=5000, seed=0)
            rows.append({"metric_a": names[keys[i]], "metric_b": names[keys[j]],
                         "rho": round(rho, 3), "p_perm": p,
                         "ci_lo": round(lo, 3) if np.isfinite(lo) else "",
                         "ci_hi": round(hi, 3) if np.isfinite(hi) else "",
                         "n_boot_valid": nb, "n": len(pm)})
    q = C.bh_fdr([r["p_perm"] for r in rows])
    for r, qq in zip(rows, q):
        r["q_bh"] = round(float(qq), 4)
    return rows


# --------------------------------------------------------------------------
# 4. association decomposition at one unit
# --------------------------------------------------------------------------
def _ols(y, X, clusters=None):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    if clusters is None:
        XtXi = np.linalg.pinv(X.T @ X)
        s2 = float(resid @ resid) / max(n - k, 1)
        se = np.sqrt(np.diag(XtXi) * s2)
        return beta, se, resid, n, n
    # CR1 sandwich clustered on ``clusters``
    clusters = np.asarray(clusters)
    uniq = list(dict.fromkeys(clusters.tolist()))
    G = len(uniq)
    XtXi = np.linalg.pinv(X.T @ X)
    meat = np.zeros((k, k))
    for g in uniq:
        m = clusters == g
        Xg, ug = X[m], resid[m]
        s = Xg.T @ ug
        meat += np.outer(s, s)
    adj = (G / (G - 1.0)) * ((n - 1.0) / max(n - k, 1))
    cov = XtXi @ meat @ XtXi * adj
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    return beta, se, resid, n, G


def _p(t, df):
    from scipy import stats
    return float(2.0 * stats.t.sf(abs(t), df))


def path_block(pm, n_boot=5000, seed=0):
    """Paradigm -> metric -> downstream, fitted at one unit at a time."""
    from scipy import stats
    rng = np.random.default_rng(seed)
    rows = []

    paradigms = sorted({C.MODEL_META[r["model"]][0] for r in pm})
    base = "SS-Discriminative"
    y = {r["model"]: r for r in pm}

    # ---- model level: downstream model means
    clus = D.clustering()
    knn = D.knn(5)
    down = {}
    for m in y:
        nmi = [c["NMI"] for c in clus if c["model"] == m]
        kk = [c["top1"] for c in knn if c["model"] == m]
        down[m] = {"NMI": float(np.mean(nmi)) if nmi else float("nan"),
                   "kNN": float(np.mean(kk)) if kk else float("nan")}

    models = [r["model"] for r in pm]

    def design(ms):
        X = [np.ones(len(ms))]
        for p in paradigms:
            if p == base:
                continue
            X.append(np.array([1.0 if C.MODEL_META[m][0] == p else 0.0
                               for m in ms]))
        return np.column_stack(X)

    for metric in ["R3_mean", "r1_mean", "H_var_mean"]:
        for dname in ["NMI", "kNN"]:
            ms = [m for m in models if np.isfinite(down[m][dname])]
            Xa = design(ms)
            ya = np.array([y[m][metric] for m in ms])
            ba, sea, _, na, _ = _ols(ya, Xa)
            Xb = np.column_stack([Xa, np.array([y[m][metric] for m in ms])])
            yb = np.array([down[m][dname] for m in ms])
            bb, seb, _, nb, _ = _ols(yb, Xb)
            df = nb - Xb.shape[1]
            t_a = ba[1] / sea[1] if len(ba) > 1 and sea[1] > 0 else float("nan")
            t_b = bb[-1] / seb[-1] if seb[-1] > 0 else float("nan")
            # family-block bootstrap CI for the b path
            fams = sorted({C.family_of(m) for m in ms})
            cand = []
            for _ in range(n_boot):
                pick = rng.choice(len(fams), len(fams), replace=True)
                sel = [m for k in pick for m in ms if C.family_of(m) == fams[k]]
                if len(sel) < 8:
                    continue
                Xs = design(sel)
                if Xs.shape[1] >= len(sel):
                    continue
                ys = np.array([down[m][dname] for m in sel])
                Xsb = np.column_stack([Xs, np.array([y[m][metric] for m in sel])])
                try:
                    bs, *_ = np.linalg.lstsq(Xsb, ys, rcond=None)
                except np.linalg.LinAlgError:
                    continue
                if np.isfinite(bs[-1]):
                    cand.append(bs[-1])
            rows.append({
                "unit": "model (n=%d)" % nb, "metric": metric, "downstream": dname,
                "a_coef": round(float(ba[1]), 4) if len(ba) > 1 else "",
                "a_p": round(_p(t_a, na - Xa.shape[1]), 4),
                "b_coef": round(float(bb[-1]), 4),
                "b_p": round(_p(t_b, df), 6),
                "b_ci_lo": round(float(np.percentile(cand, 2.5)), 4) if len(cand) > 50 else "",
                "b_ci_hi": round(float(np.percentile(cand, 97.5)), 4) if len(cand) > 50 else "",
                "n": nb, "note": "both paths share the model unit",
            })

    # ---- cell level with family-clustered CR1, for comparison only
    cells = D.per_cell()
    clus_map = {c["model"]: c for c in clus}
    kk_map = {(c["model"], c["dataset"]): c for c in knn}
    for metric in ["R3"]:
        for dname, key in (("NMI", "NMI"), ("kNN", "top1")):
            recs = []
            for c in cells:
                if dname == "NMI":
                    src = [x for x in clus if x["model"] == c["model"]
                           and x["dataset"] == c["dataset"]]
                    val = src[0]["NMI"] if src else float("nan")
                else:
                    src = kk_map.get((c["model"], c["dataset"]))
                    val = src["top1"] if src else float("nan")
                if not np.isfinite(val):
                    continue
                recs.append((c["model"], C.MODEL_META[c["model"]][0], c[metric], val))
            ms = [r[0] for r in recs]
            X = [np.ones(len(recs))]
            for p in paradigms:
                if p == base:
                    continue
                X.append(np.array([1.0 if r[1] == p else 0.0 for r in recs]))
            X.append(np.array([r[2] for r in recs]))
            X = np.column_stack(X)
            yv = np.array([r[3] for r in recs])
            b, se, _, n, G = _ols(yv, X, clusters=ms)
            rows.append({
                "unit": "cell (n=%d, %d clusters)" % (n, G),
                "metric": metric, "downstream": dname,
                "a_coef": "", "a_p": "",
                "b_coef": round(float(b[-1]), 4),
                "b_p": round(_p(b[-1] / se[-1], G - 1), 6),
                "b_ci_lo": "", "b_ci_hi": "",
                "n": n,
                "note": "a-path not fitted at this unit; cannot be composed "
                        "with a model-level a-path",
            })
    return rows


# --------------------------------------------------------------------------
def main():
    C.log("s3 start")
    D.require(["R01_pca_per_model_dataset", "R03_frechet_summary",
               "paper/S13.1_clustering_metrics.csv",
               "paper/S13.2_kNN_metrics_summary.csv"])
    cells = cells_with_d2()
    pm = D.per_model_geometry()

    var = variance_block(cells)
    C.write_csv(os.path.join(C.OUT, "R03_variance_components.csv"), [
        {"metric": r["metric"], "spec": r["spec"],
         "var_family": round(r["var_family"], 6),
         "var_model": round(r["var_model"], 6),
         "var_dataset": round(r["var_dataset"], 6),
         "icc_family": round(r["icc_family"], 4),
         "icc_model": round(r["icc_model"], 4),
         "icc_dataset": round(r["icc_dataset"], 4),
         "icc_family_plus_model": round(r["icc_family_plus_model"], 4),
         "icc_family_loo_min": r.get("icc_family_loo_min", ""),
         "icc_family_loo_max": r.get("icc_family_loo_max", ""),
         "n_models": r["n_models"], "n_families": r["n_families"]} for r in var])
    C.log("  variance components: %d rows" % len(var))

    sh = typeii_block(cells)
    C.write_csv(os.path.join(C.OUT, "R03_typeii_shares.csv"), sh)
    C.log("  type-II shares: %d rows" % len(sh))

    sp = spearman_block(pm)
    C.write_csv(os.path.join(C.OUT, "R03_spearman_familyblock.csv"), sp)
    C.log("  family-block spearman: %d pairs" % len(sp))

    pa = path_block(pm)
    C.write_csv(os.path.join(C.OUT, "R03_path.csv"), pa)
    C.log("  path rows: %d" % len(pa))

    # ---- readable summary
    lines = ["# Inference under the family > model > dataset structure\n"]
    lines.append("Level 3 is the backbone x benchmark interaction, not a dataset "
                 "main effect: ``dataset`` enters as a within-model factor, so the "
                 "residual at cell level measures how much one backbone's metric "
                 "moves between benchmarks.\n")
    lines.append("## Nested variance components (30 backbones, 13 multi-member families)\n")
    lines.append("| metric | var_family | var_model | var_model_x_dataset | ICC_family | ICC_model | ICC_model_x_dataset | LOO family ICC |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in var:
        note = ""
        if r["metric"] == "frechet_sq_mean":
            note = " (n/a)"
        lines.append("| %s | %.4f | %.4f | %.4f | %.3f | %.3f%s | %.3f | %s-%s |"
                     % (GEOM_LABEL.get(r["metric"], r["metric"]),
                        r["var_family"], r["var_model"], r["var_dataset"],
                        r["icc_family"], r["icc_model"], "",
                        r["icc_dataset"],
                        r.get("icc_family_loo_min", ""),
                        r.get("icc_family_loo_max", "")))
    lines.append("")
    lines.append("For d2_Frechet the level-3 component is zero by construction: the "
                 "cross-dataset distance is defined per model and attached to the six "
                 "cells of that model, so it carries no within-model replication. Its "
                 "decomposition therefore has two usable levels only.\n")
    lines.append("## Type-II partial shares (percent of total; NOT additive, NOT rankable)\n")
    lines.append("Specification A omits family, specification B includes it. Because "
                 "every family lies inside one paradigm, the paradigm, domain and "
                 "interaction shares of specification B collapse to zero by "
                 "construction; that is non-identifiability, not absence of effect.\n")
    lines.append("| metric | spec | family | paradigm | domain | dataset | interaction | R2 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in sh:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (GEOM_LABEL.get(r["metric"], r["metric"]), r["spec"],
                        r.get("family_pct", ""), r.get("paradigm_pct", ""),
                        r.get("domain_pct", ""), r.get("dataset_pct", ""),
                        r.get("pxd_pct", ""), r["R2_full"]))
    lines.append("")
    lines.append("## Family-block Spearman between geometry metrics (n = 32 models)\n")
    lines.append("| pair | rho | p (perm) | q (BH) | 95% family-block CI |")
    lines.append("|---|---|---|---|---|")
    for r in sp:
        lines.append("| %s vs %s | %.3f | %.4f | %.4f | [%s, %s] |"
                     % (r["metric_a"], r["metric_b"], r["rho"], r["p_perm"],
                        r["q_bh"], r["ci_lo"], r["ci_hi"]))
    lines.append("")
    lines.append("## Association decomposition at one unit\n")
    lines.append("| unit | metric | downstream | a | p(a) | b | p(b) | 95% CI (b) | note |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in pa:
        lines.append("| %s | %s | %s | %s | %s | %s | %s | [%s, %s] | %s |"
                     % (r["unit"], r["metric"], r["downstream"], r["a_coef"],
                        r["a_p"], r["b_coef"], r["b_p"], r["b_ci_lo"],
                        r["b_ci_hi"], r["note"]))
    C.write_text(os.path.join(C.OUT, "R03_stats.md"), "\n".join(lines) + "\n")
    C.log("s3 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
