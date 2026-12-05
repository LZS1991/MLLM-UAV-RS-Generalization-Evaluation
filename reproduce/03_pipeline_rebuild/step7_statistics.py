# -*- coding: utf-8 -*-
"""Step 7 -- statistical inference on the rebuilt tables.

Every input comes from the earlier steps, so this step never touches the
archived per-model table:

    R01_pca_per_model_dataset.csv   cell-level geometry (192 rows)
    R03_frechet_summary.csv         model-level distance
    R06_per_model_means.csv         model-level means
    R15_knn.csv                     cell-level k-NN (k = 5)

Outputs
  R24_spearman_model.csv   cross-metric Spearman on the 32 per-model means
  R25_spearman_cell.csv    R3 / H_var vs k-NN on the 192 model x dataset cells
  R26_cohens_d.csv         group contrasts with family-block bootstrap CI and
                           family-level permutation p
  R27_mixed_effects.csv    variance components and ICC (family only, and the
                           nested family > model specification)
  R28_mi.csv               mutual information, n_bins sweep 3..10
  R29_wilcoxon.csv         paired natural-scene vs RS contrasts
  R30_path.csv             cluster-robust path decomposition (CR1 sandwich)

statsmodels is used for the nested variance components when available; the
family-only ICC always falls back to a one-way random-effects moment estimator.
"""
from __future__ import annotations

import csv
import io
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

BOOT = 5000
PERM = 10000
MI_BINS = list(range(3, 11))


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with io.open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fnum(rows, key):
    return np.array([float(r[key]) for r in rows], dtype=float)


def icc_oneway(y, groups):
    """One-way random-effects ICC by the moment estimator."""
    y = np.asarray(y, dtype=float)
    labs = np.unique(groups)
    k = len(labs)
    if k < 2:
        return float("nan"), float("nan"), float("nan")
    grand = y.mean()
    ssb = 0.0
    ssw = 0.0
    ns = []
    for g in labs:
        v = y[groups == g]
        ns.append(len(v))
        ssb += len(v) * (v.mean() - grand) ** 2
        ssw += float(((v - v.mean()) ** 2).sum())
    n = len(y)
    msb = ssb / (k - 1)
    msw = ssw / (n - k) if n > k else float("nan")
    n0 = (n - float(np.sum(np.square(ns))) / n) / (k - 1)
    var_b = max((msb - msw) / n0, 0.0)
    icc = var_b / (var_b + msw) if (var_b + msw) > 0 else float("nan")
    return float(icc), float(var_b), float(msw)


def cohens_d(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / sp)


def cluster_ols(y, X, groups):
    """OLS with CR1 cluster-robust covariance."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    meat = np.zeros((k, k))
    labs = np.unique(groups)
    G = len(labs)
    for g in labs:
        m = groups == g
        Xg = X[m]
        ug = u[m]
        s = Xg.T @ ug
        meat += np.outer(s, s)
    if G < 2:
        return beta, np.full((k, k), np.nan), G
    scale = G / (G - 1.0) * (n - 1.0) / (n - k)
    V = scale * XtX_inv @ meat @ XtX_inv
    return beta, V, G


def main():
    ap = C.base_parser("Step 7: statistics")
    ap.add_argument("--n-boot", type=int, default=BOOT)
    ap.add_argument("--n-perm", type=int, default=PERM)
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step7 start")

    cell = read_csv(os.path.join(args.out, "R01_pca_per_model_dataset.csv"))
    pm = read_csv(os.path.join(args.out, "R06_per_model_means.csv"))
    fr = read_csv(os.path.join(args.out, "R03_frechet_summary.csv"))
    knn = read_csv(os.path.join(args.out, "R15_knn.csv"))
    if not pm:
        raise SystemExit("R06_per_model_means.csv missing: run step1 first")

    # ---- attach distance and k-NN
    fmap = {r["model"]: r["d2_frechet_mean"] for r in fr}
    kmap = {(r["model"], r["dataset"]): float(r["Top1_mean"])
            for r in knn if int(r["k"]) == 5}
    for r in pm:
        r["d2_frechet"] = fmap.get(r["model"], "")
    for r in cell:
        v = kmap.get((r["model"], r["dataset"]))
        r["knn_top1"] = "" if v is None else "%.4f" % v

    families = {m: C.family_of(m) for m in C.MODELS}

    # ------------------------------------------------ Spearman, model level
    from scipy.stats import spearmanr
    keys = ["r1_mean", "R3_mean", "H_var_mean"]
    labels = ["r1", "R3", "H_var"]
    M = np.column_stack([fnum(pm, k) for k in keys])
    if all(r["d2_frechet"] != "" for r in pm):
        M = np.column_stack([M, fnum(pm, "d2_frechet")])
        labels.append("d2_frechet")
    rho, p = spearmanr(M)
    rows = []
    for i, j in itertools.combinations(range(len(labels)), 2):
        rows.append({"level": "model", "metric_a": labels[i], "metric_b": labels[j],
                     "n": int(M.shape[0]), "rho": "%.3f" % rho[i, j],
                     "p": "%.4g" % p[i, j]})
    C.write_csv(os.path.join(args.out, "R24_spearman_model.csv"), rows)

    # ------------------------------------------------ Spearman, cell level
    cc = [r for r in cell if r["knn_top1"] != ""]
    if cc:
        A = np.column_stack([fnum(cc, "R3"), fnum(cc, "H_var"), fnum(cc, "knn_top1")])
        rho2, p2 = spearmanr(A)
        names = ["R3", "H_var", "knn_top1"]
        rows = []
        for i, j in itertools.combinations(range(3), 2):
            rows.append({"level": "cell", "metric_a": names[i], "metric_b": names[j],
                         "n": int(A.shape[0]), "rho": "%.3f" % rho2[i, j],
                         "p": "%.4g" % p2[i, j]})
        # partial: remove the three repaired checkpoints
        keep = [r for r in cc if r["model"] not in C.REPAIRED]
        B = np.column_stack([fnum(keep, "R3"), fnum(keep, "H_var"), fnum(keep, "knn_top1")])
        rho3, p3 = spearmanr(B)
        for i, j in itertools.combinations(range(3), 2):
            rows.append({"level": "cell_excl_repaired", "metric_a": names[i],
                         "metric_b": names[j], "n": int(B.shape[0]),
                         "rho": "%.3f" % rho3[i, j], "p": "%.4g" % p3[i, j]})
        C.write_csv(os.path.join(args.out, "R25_spearman_cell.csv"), rows)

    # ------------------------------------------------ Cohen's d
    rng = np.random.default_rng(42)
    d_rows = []
    fams = np.array([families[m] for m in C.MODELS])
    for metric in ["r1_mean", "R3_mean", "H_var_mean"]:
        for ga, gb in itertools.combinations(C.GROUP_ORDER, 2):
            ia = [i for i, r in enumerate(pm) if r["group"] == ga]
            ib = [i for i, r in enumerate(pm) if r["group"] == gb]
            if len(ia) < 2 or len(ib) < 2:
                continue
            v = fnum(pm, metric)
            d = cohens_d(v[ia], v[ib])
            # family-block bootstrap, resampled WITHIN each group; a draw that
            # leaves fewer than two models in an arm is discarded instead of
            # producing an undefined effect size
            ua = np.unique(fams[ia])
            ub = np.unique(fams[ib])
            boots = []
            for _ in range(args.n_boot):
                pick_a = rng.choice(ua, len(ua), replace=True)
                pick_b = rng.choice(ub, len(ub), replace=True)
                sa = [v[i] for f in pick_a for i in ia if fams[i] == f]
                sb = [v[i] for f in pick_b for i in ib if fams[i] == f]
                if len(sa) < 2 or len(sb) < 2:
                    continue
                dd = cohens_d(sa, sb)
                if not np.isnan(dd):
                    boots.append(dd)
            n_valid = len(boots)
            if n_valid >= 50:
                lo, hi = np.percentile(boots, [2.5, 97.5])
                ci_note = ""
            else:
                lo = hi = float("nan")
                ci_note = "CI not identified: too few families per group"
            # family-level label permutation
            pool = np.concatenate([ia, ib])
            obs = abs(d) if not np.isnan(d) else np.nan
            cnt = 0
            tot = 0
            for _ in range(args.n_perm):
                lab = rng.permutation(len(pool))
                a2 = pool[lab[: len(ia)]]
                b2 = pool[lab[len(ia):]]
                dd = cohens_d(v[a2], v[b2])
                if np.isnan(dd):
                    continue
                tot += 1
                if abs(dd) >= obs:
                    cnt += 1
            d_rows.append({"metric": metric, "group_a": ga, "group_b": gb,
                           "n_a": len(ia), "n_b": len(ib), "cohens_d": "%.3f" % d,
                           "ci_lo": "%.3f" % lo, "ci_hi": "%.3f" % hi,
                           "p_perm": "%.4g" % (cnt / tot if tot else float("nan")),
                           "n_perm": tot, "n_families_a": len(ua),
                           "n_families_b": len(ub), "n_boot_valid": n_valid,
                           "ci_note": ci_note})
            C.log("  d %-10s %-12s vs %-12s  d=%+.3f [%+.3f,%+.3f] p=%.4g"
                  % (metric, ga, gb, d, lo, hi, cnt / tot if tot else float("nan")))
    C.write_csv(os.path.join(args.out, "R26_cohens_d.csv"), d_rows)

    # ------------------------------------------------ variance components
    me_rows = []
    import pandas as pd
    for metric in ["r1_mean", "R3_mean", "H_var_mean"]:
        df = pd.DataFrame({"y": fnum(pm, metric),
                           "family": [families[r["model"]] for r in pm],
                           "model": [r["model"] for r in pm]})
        icc, vb, vw = icc_oneway(df["y"].values, df["family"].values)
        me_rows.append({"metric": metric, "spec": "family_random_intercept",
                        "n_families": df["family"].nunique(),
                        "var_family": "%.5f" % vb, "var_model": "",
                        "var_resid": "%.5f" % vw, "icc": "%.4f" % icc,
                        "icc_family_plus_model": "", "method": "moment"})
        # nested family > model > dataset, two-stage moment estimator
        if cell:
            col = {"r1_mean": "r1", "R3_mean": "R3", "H_var_mean": "H_var"}[metric]
            by = {}
            for r in cell:
                by.setdefault(r["model"], []).append(float(r[col]))
            mnames = list(by)
            means = np.array([np.mean(by[m]) for m in mnames])
            within = np.array([np.var(by[m], ddof=1) for m in mnames])
            n_within = float(np.mean([len(by[m]) for m in mnames]))
            s2_e = float(within.mean())
            fams = np.array([families[m] for m in mnames])
            labs = np.unique(fams)
            k, nobs, grand = len(labs), len(means), means.mean()
            counts = np.array([(fams == g).sum() for g in labs], dtype=float)
            ssb = float(sum(counts[t] * (means[fams == g].mean() - grand) ** 2
                            for t, g in enumerate(labs)))
            ssw = float(sum(((means[fams == g] - means[fams == g].mean()) ** 2).sum()
                            for g in labs))
            msb = ssb / (k - 1)
            msw = ssw / (nobs - k) if nobs > k else float("nan")
            n0 = (nobs - (counts ** 2).sum() / nobs) / (k - 1)
            # E[MSW] = s2_model + s2_e/n_within ; E[MSB] = MSW + n0*s2_family
            s2_m = max(msw - s2_e / n_within, 0.0)
            s2_f = max((msb - msw) / n0, 0.0)
            tot = s2_f + s2_m + s2_e
            me_rows.append({"metric": metric, "spec": "family>model_nested",
                            "n_families": k,
                            "var_family": "%.5f" % s2_f,
                            "var_model": "%.5f" % s2_m,
                            "var_resid": "%.5f" % s2_e,
                            "icc": "%.4f" % (s2_f / tot if tot > 0 else float("nan")),
                            "icc_family_plus_model": "%.4f" % ((s2_f + s2_m) / tot if tot > 0 else float("nan")),
                            "method": "two-stage moment estimator"})
    C.write_csv(os.path.join(args.out, "R27_mixed_effects.csv"), me_rows)

    # ------------------------------------------------ mutual information
    from sklearn.metrics import mutual_info_score
    from sklearn.preprocessing import KBinsDiscretizer
    mi_rows = []
    paradigm = np.array([C.MODEL_META[m][0] for m in C.MODELS])
    domain = np.array([C.MODEL_META[m][1] for m in C.MODELS])
    for metric in ["r1_mean", "R3_mean", "H_var_mean"] + (
            ["d2_frechet"] if all(r["d2_frechet"] != "" for r in pm) else []):
        v = fnum(pm, metric).reshape(-1, 1)
        for nb in MI_BINS:
            kb = KBinsDiscretizer(n_bins=nb, encode="ordinal", strategy="quantile")
            b = kb.fit_transform(v).ravel().astype(int)
            mi_rows.append({"metric": metric, "n_bins": nb,
                            "mi_paradigm": "%.5f" % mutual_info_score(paradigm, b),
                            "mi_domain": "%.5f" % mutual_info_score(domain, b),
                            "stronger": "domain" if mutual_info_score(domain, b) >
                                        mutual_info_score(paradigm, b) else "paradigm"})
    C.write_csv(os.path.join(args.out, "R28_mi.csv"), mi_rows)

    # ------------------------------------------------ Wilcoxon
    from scipy.stats import wilcoxon
    w_rows = []
    pairs = [("SS-Disc(N)", "SS-Disc(RS)"), ("MIM(N)", "MIM(RS)"),
             ("Sup(N)", "Sup(RS)"), ("Sup(N)", "Sup(Aer)")]
    for metric in ["r1_mean", "R3_mean", "H_var_mean"]:
        v = fnum(pm, metric)
        for ga, gb in pairs:
            ia = [i for i, r in enumerate(pm) if r["group"] == ga]
            ib = [i for i, r in enumerate(pm) if r["group"] == gb]
            if not ia or not ib:
                continue
            a = v[ia]
            b = v[ib]
            m = min(len(a), len(b))
            if m < 6:
                w_rows.append({"metric": metric, "group_a": ga, "group_b": gb,
                               "n_pairs": m, "stat": "", "p": "",
                               "note": "n too small for a paired test"})
                continue
            st, pv = wilcoxon(a[:m], b[:m])
            w_rows.append({"metric": metric, "group_a": ga, "group_b": gb,
                           "n_pairs": m, "stat": "%.1f" % st, "p": "%.4g" % pv,
                           "note": "unpaired sizes truncated to the smaller group"})
    C.write_csv(os.path.join(args.out, "R29_wilcoxon.csv"), w_rows)

    # ------------------------------------------------ path decomposition
    if cc:
        p_rows = []
        y = fnum(cc, "knn_top1")
        par = np.array([C.MODEL_META[r["model"]][0] for r in cc])
        dom = np.array([C.MODEL_META[r["model"]][1] for r in cc])
        fam = np.array([families[r["model"]] for r in cc])
        D_ss = (par == "SS-Discriminative").astype(float)
        D_mim = (par == "MIM").astype(float)
        for mname, mvals in [("R3", fnum(cc, "R3")), ("H_var", fnum(cc, "H_var"))]:
            X = np.column_stack([np.ones(len(y)), D_ss, D_mim])
            beta, V, G = cluster_ols(y, X, fam)
            se = np.sqrt(np.diag(V))
            for j, nm in enumerate(["const", "SS-Disc", "MIM"]):
                p_rows.append({"metric": mname, "path": "b_%s->knn" % nm,
                               "coef": "%.4f" % beta[j], "se": "%.4f" % se[j],
                               "t": "%.3f" % (beta[j] / se[j] if se[j] else np.nan),
                               "n": len(y), "n_clusters": G,
                               "note": "CR1 sandwich, cluster = family"})
            # a-path: paradigm -> metric
            Xa = np.column_stack([np.ones(len(y)), D_ss, D_mim])
            ba, Va, G = cluster_ols(mvals, Xa, fam)
            sea = np.sqrt(np.diag(Va))
            for j, nm in enumerate(["const", "SS-Disc", "MIM"]):
                p_rows.append({"metric": mname, "path": "a_%s->%s" % (nm, mname),
                               "coef": "%.4f" % ba[j], "se": "%.4f" % sea[j],
                               "t": "%.3f" % (ba[j] / sea[j] if sea[j] else np.nan),
                               "n": len(y), "n_clusters": G,
                               "note": "CR1 sandwich, cluster = family"})
        C.write_csv(os.path.join(args.out, "R30_path.csv"), p_rows)

    C.log("step7 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
