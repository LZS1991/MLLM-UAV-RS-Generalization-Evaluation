# -*- coding: utf-8 -*-
"""s1: Fr\'echet robustness under three standardisation protocols.

The published distance standardises each dataset pair on its pooled matrix
(scheme A).  Two alternatives are computed here:

  B  shared standardisation: one mean/standard-deviation vector per model,
     estimated on the pooled six-dataset matrix, applied to all six datasets.
     The 15 pair distances then live in one common transform.
  C  equal sample size: every dataset is reduced to n=2000 images with five
     independent draws; the pair standardisation of scheme A is kept, so the
     only difference from A is that both members of a pair have equal n.

Implementation note.  Standardisation is a diagonal affine map, so a pair
distance can be evaluated from raw per-dataset moments instead of from the
stacked matrices:

    Z = (X - 1 m^T) D^-1
    Z^T Z = D^-1 (S_raw - c m^T - m c^T + n m m^T) D^-1,   c = X^T 1
    mean(Z) = (mu - m) / s

with S_raw = X^T X.  Six raw moment sets per model therefore replace thirty
stacked-matrix passes, which keeps the full-sample scheme A inside the same
run and makes the three schemes directly comparable.
"""
from __future__ import annotations

import argparse
import itertools
import os

import numpy as np

import common as C

PAIRS = list(itertools.combinations(C.CLS_DATASETS, 2))
N_SUB = 2000
DRAWS = 5
SEED = 20261115


def raw_moments(X):
    """Return n, colsum, X^T X in float64."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    c = X.sum(axis=0)
    S = X.T @ X
    return n, c, S


def std_from_moments(mom_list):
    """Pooled per-dimension mean and population sd over several moment sets.

    ``c`` and ``S`` are raw sums, so they add; only ``N`` adds the counts.  An
    earlier version multiplied the sums by the sample sizes, which silently
    rescaled the standardisation and made the pair distances incomparable with
    the archived values.
    """
    N = float(sum(m[0] for m in mom_list))
    c = sum(m[1] for m in mom_list)
    S = sum(m[2] for m in mom_list)
    mu = c / N
    var = np.diag(S) / N - mu ** 2
    var = np.clip(var, 0.0, None)
    sd = np.sqrt(var)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return mu, sd


def pair_from_moments(m1, m2, mu, sd):
    """Squared Frechet between two datasets after the diagonal map (mu, sd)."""
    out = []
    for n, c, S in (m1, m2):
        A = S - np.outer(c, mu) - np.outer(mu, c) + n * np.outer(mu, mu)
        # rescale rows/cols by 1/sd
        A = A / sd[:, None] / sd[None, :]
        mean_z = (c / n - mu) / sd
        out.append((n, mean_z, A))
    (n1, m1z, Z1), (n2, m2z, Z2) = out
    SA = (Z1 - n1 * np.outer(m1z, m1z)) / (n1 - 1)
    SB = (Z2 - n2 * np.outer(m2z, m2z)) / (n2 - 1)
    mean_term = float(np.sum((m1z - m2z) ** 2))
    # Tr((SA^.5 SB SA^.5)^.5) = sum of sqrt of the eigenvalues of SA SB
    ev = np.linalg.eigvals(SA @ SB)
    ev = np.clip(ev.real, 0.0, None)
    cross = float(np.sqrt(ev).sum())
    cov_term = float(np.trace(SA) + np.trace(SB) - 2.0 * cross)
    return mean_term, cov_term


def _load_existing():
    """Reuse the three per-pair tables written by a previous run.

    The full pass takes about half an hour on a laptop, and everything after it
    is arithmetic on 480 x 3 numbers.  When the three tables are on disk and
    complete for every backbone, rebuild the summary from them instead of
    recomputing the moments.
    """
    names = {2: "R01_frechet_pairs_schemeA.csv",
             1: "R01_frechet_pairs_schemeB.csv",
             0: "R01_frechet_pairs_schemeC.csv"}
    out = []
    for _, f in sorted(names.items()):
        p = os.path.join(C.OUT, f)
        if not os.path.isfile(p):
            return None
        rows = C.read_csv_rows(p)
        if len(rows) != len(C.MODELS) * len(PAIRS):
            return None
        out.append(rows)
    return out


def main():
    ap = argparse.ArgumentParser(description="Frechet robustness, three schemes")
    ap.add_argument("--force", action="store_true",
                    help="recompute even when the three per-pair tables exist")
    args = ap.parse_args()

    C.log("s1 start (pairs=%d, n_sub=%d, draws=%d)" % (len(PAIRS), N_SUB, DRAWS))
    if not C.CACHE or not os.path.isdir(C.CACHE):
        raise C.SkipStep(
            "the feature cache is not on this machine; this step reads the raw "
            "feature matrices.\n" + C.search_report())

    rows_a = rows_b = rows_c = None
    if not args.force:
        got = _load_existing()
        if got is not None:
            rows_c, rows_b, rows_a = got
            for r in rows_a + rows_b + rows_c:
                for k in ("d2", "d2_mean", "d2_sd", "mean_term", "cov_term"):
                    if k in r:
                        r[k] = float(r[k])
            C.log("  REUSE: read the three per-pair tables from %s "
                  "(%d pairs each); no recomputation" % (C.OUT, len(rows_a)))

    if rows_a is not None:
        _summarise(rows_a, rows_b, rows_c, reused=True, skipped=[])
        return

    rng = np.random.default_rng(SEED)

    rows_a, rows_b, rows_c = [], [], []
    skipped = []
    for mi, model in enumerate(C.MODELS):
        full_mom, sub_mom = {}, {}
        try:
            for d in C.CLS_DATASETS:
                X, src, _ = C.load(model, d)
                full_mom[d] = raw_moments(X)
                picks = []
                for k in range(DRAWS):
                    idx = rng.choice(X.shape[0], N_SUB, replace=False)
                    picks.append(raw_moments(X[idx]))
                sub_mom[d] = picks
                del X
        except SystemExit:
            # one missing cell drops the whole model: the 15 pair distances and
            # the scheme-B standardisation both need all six datasets
            skipped.append(model)
            C.log("  SKIP %s (at least one feature cell is not on this machine)"
                  % model)
            continue

        # ---- scheme A: per-pair pooled standardisation, full sample
        a_vals = {}
        for d1, d2 in PAIRS:
            mu, sd = std_from_moments([full_mom[d1], full_mom[d2]])
            mt, ct = pair_from_moments(full_mom[d1], full_mom[d2], mu, sd)
            a_vals[(d1, d2)] = (mt, ct)
            rows_a.append({"model": model, "dataset_a": d1, "dataset_b": d2,
                           "mean_term": round(mt, 4), "cov_term": round(ct, 4),
                           "d2": round(mt + ct, 4)})

        # ---- scheme B: one standardisation per model over the six datasets
        mu_b, sd_b = std_from_moments([full_mom[d] for d in C.CLS_DATASETS])
        b_vals = {}
        for d1, d2 in PAIRS:
            mt, ct = pair_from_moments(full_mom[d1], full_mom[d2], mu_b, sd_b)
            b_vals[(d1, d2)] = (mt, ct)
            rows_b.append({"model": model, "dataset_a": d1, "dataset_b": d2,
                           "mean_term": round(mt, 4), "cov_term": round(ct, 4),
                           "d2": round(mt + ct, 4)})

        # ---- scheme C: equal sample size, five draws
        acc = {p: [] for p in PAIRS}
        for k in range(DRAWS):
            mom = {d: sub_mom[d][k] for d in C.CLS_DATASETS}
            for d1, d2 in PAIRS:
                mu, sd = std_from_moments([mom[d1], mom[d2]])
                mt, ct = pair_from_moments(mom[d1], mom[d2], mu, sd)
                acc[(d1, d2)].append(mt + ct)
        c_vals = {}
        for d1, d2 in PAIRS:
            v = acc[(d1, d2)]
            c_vals[(d1, d2)] = float(np.mean(v))
            rows_c.append({"model": model, "dataset_a": d1, "dataset_b": d2,
                           "d2_mean": round(float(np.mean(v)), 4),
                           "d2_sd": round(float(np.std(v, ddof=1)), 4),
                           "draws": DRAWS})

        C.log("  %-26s d2 A=%.2f B=%.2f C=%.2f"
              % (model,
                 np.mean([m + c for m, c in a_vals.values()]),
                 np.mean([m + c for m, c in b_vals.values()]),
                 np.mean(list(c_vals.values()))))

    if not rows_a:
        raise C.SkipStep(
            "no backbone has all six feature cells on this machine; "
            "the Frechet robustness schemes need the raw matrices.\n"
            + C.search_report())
    C.log("  models covered: %d of %d%s"
          % (len(C.MODELS) - len(skipped), len(C.MODELS),
             (" (skipped: " + ", ".join(skipped) + ")") if skipped else ""))
    C.write_csv(os.path.join(C.OUT, "R01_frechet_pairs_schemeA.csv"), rows_a)
    C.write_csv(os.path.join(C.OUT, "R01_frechet_pairs_schemeB.csv"), rows_b)
    C.write_csv(os.path.join(C.OUT, "R01_frechet_pairs_schemeC.csv"), rows_c)
    _summarise(rows_a, rows_b, rows_c, skipped=skipped)


def _summarise(rows_a, rows_b, rows_c, reused=False, skipped=()):
    """Rank comparison across the three schemes.

    Reads nothing but the three per-pair tables, so it can be re-run on its own
    after the expensive pass has already been done once.
    """
    # ---- model summary + rank comparison
    def mean_by_model(rows, key):
        out = {}
        for r in rows:
            out.setdefault(r["model"], []).append(r[key])
        return {m: float(np.mean(v)) for m, v in out.items()}

    mA = mean_by_model(rows_a, "d2")
    mB = mean_by_model(rows_b, "d2")
    # scheme C is averaged over five draws, so its column is d2_mean; keep the
    # fallback so a table written by an older run is still readable
    mC = mean_by_model(rows_c, "d2_mean" if rows_c and "d2_mean" in rows_c[0]
                       else "d2")
    order = {m: i for i, m in enumerate(C.MODELS)}
    rankA = {m: int(r) for m, r in zip(
        C.MODELS, C.rankdata([mA[m] for m in C.MODELS]))}
    rankB = {m: int(r) for m, r in zip(
        C.MODELS, C.rankdata([mB[m] for m in C.MODELS]))}
    rankC = {m: int(r) for m, r in zip(
        C.MODELS, C.rankdata([mC[m] for m in C.MODELS]))}

    # published distances from the frozen 2026-11-15 recomputation
    pub = {}
    p_pub = C.prev_path("R03_frechet_summary.csv")
    if os.path.isfile(p_pub):
        import csv
        with open(p_pub, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                key = r.get("model") or r.get("Model")
                val = (r.get("d2_frechet_mean") or r.get("d2_mean")
                       or r.get("mean_d2") or r.get("d2"))
                if key and val:
                    try:
                        pub[key] = float(val)
                    except ValueError:
                        pass

    summ = []
    for m in C.MODELS:
        summ.append({
            "model": m, "group": C.model_group(m),
            "d2_A": round(mA[m], 3), "d2_B": round(mB[m], 3), "d2_C": round(mC[m], 3),
            "rank_A": rankA[m], "rank_B": rankB[m], "rank_C": rankC[m],
            "d2_published": round(pub[m], 3) if m in pub else "",
            "delta_A_vs_published": round(mA[m] - pub[m], 3) if m in pub else "",
        })
    C.write_csv(os.path.join(C.OUT, "R01_frechet_model_summary.csv"), summ)

    vec = lambda dic: np.array([dic[m] for m in C.MODELS])
    stats = {
        "spearman_A_B": C.spearman(vec(mA), vec(mB)),
        "spearman_A_C": C.spearman(vec(mA), vec(mC)),
        "kendall_A_B": C.kendall(vec(mA), vec(mB)),
        "kendall_A_C": C.kendall(vec(mA), vec(mC)),
        "max_abs_rank_change_A_B": int(np.max(np.abs(vec(rankA) - vec(rankB)))),
        "max_abs_rank_change_A_C": int(np.max(np.abs(vec(rankA) - vec(rankC)))),
        "gfm": {k: {"A": mA["GFM_SwinB"], "B": mB["GFM_SwinB"], "C": mC["GFM_SwinB"],
                    "rank": [rankA["GFM_SwinB"], rankB["GFM_SwinB"], rankC["GFM_SwinB"]]}
                for k in ["gfm"]},
        "mtp_b_rank": [rankA["MTP_ViT_B_RVSA"], rankB["MTP_ViT_B_RVSA"], rankC["MTP_ViT_B_RVSA"]],
        "mtp_l_rank": [rankA["MTP_ViT_L_RVSA"], rankB["MTP_ViT_L_RVSA"], rankC["MTP_ViT_L_RVSA"]],
        "eva02_l_rank": [rankA["timm-eva02-large"], rankB["timm-eva02-large"], rankC["timm-eva02-large"]],
    }
    C.write_json(os.path.join(C.OUT, "R01_frechet_robustness.json"), stats)

    lines = ["# Fr\\'echet robustness: three standardisation protocols\n",
             "Pairs: %d, models: %d. Scheme C uses n=%d per dataset and %d draws.\n"
             % (len(PAIRS), len(C.MODELS), N_SUB, DRAWS),
             "| statistic | value |", "|---|---|",
             "| Spearman (A vs B) | %.3f |" % stats["spearman_A_B"],
             "| Kendall  (A vs B) | %.3f |" % stats["kendall_A_B"],
             "| Spearman (A vs C) | %.3f |" % stats["spearman_A_C"],
             "| Kendall  (A vs C) | %.3f |" % stats["kendall_A_C"],
             "| max rank change, A to B | %d |" % stats["max_abs_rank_change_A_B"],
             "| max rank change, A to C | %d |" % stats["max_abs_rank_change_A_C"],
             ""]
    if reused:
        lines.append("Built from the existing per-pair tables; the raw features "
                     "were not read again.\n")
    if pub:
        dmax = max(abs(mA[m] - pub[m]) for m in C.MODELS if m in pub)
        lines.append("Max |scheme A - published| over %d models: %.4f "
                     "(implementation check)\n" % (len(pub), dmax))
    C.write_text(os.path.join(C.OUT, "R01_frechet_robustness.md"), "\n".join(lines) + "\n")
    C.log("s1 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
