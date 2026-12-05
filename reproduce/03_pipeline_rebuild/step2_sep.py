# -*- coding: utf-8 -*-
"""Step 2 -- spectral energy profile (SEP): LC / H_spec / SD.

Outputs
  R07_sep.csv          main table at K=10, n_low=3, 1000 seeded samples
  R08_sep_sweep.csv    K sensitivity over {5,7,10,15,20,30}
  R09_sep_checks.csv   coordinate-permutation and DC-removal checks

Note on reproducibility: the archived script drew its 1000-sample subset with
an unseeded np.random.choice, so the published SEP values differ between runs
at the third decimal. This step fixes the seed (default 0) and records it, so
the numbers become reproducible while staying inside that run-to-run band.
The permutation count is exposed as --n-perm because the archived S11a used
2000 permutations for two models only.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

K_MAIN = 10
K_SWEEP = [5, 7, 10, 15, 20, 30]
N_LOW = 3


def profile_at(X, K, n_low=N_LOW):
    P = np.zeros((X.shape[0], K))
    for n in range(X.shape[0]):
        P[n] = C.sep_1d_fft(X[n], K=K)
    p = P.mean(axis=0)
    p = p / p.sum()
    return p


def main():
    ap = C.base_parser("Step 2: SEP")
    ap.add_argument("--n-perm", type=int, default=200,
                    help="coordinate permutations for the stability check")
    ap.add_argument("--max-samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    C.ensure_dir(args.out)
    C.set_log(os.path.join(args.out, "run_log.txt"))
    C.log("step2 start (K=%d, n_low=%d, n_perm=%d)" % (K_MAIN, N_LOW, args.n_perm))
    feat_dirs, models, datasets = C.resolve_common(args)

    main_rows, sweep_rows, check_rows = [], [], []
    rng = np.random.default_rng(args.seed)

    for m in models:
        for d in datasets:
            X, p = C.load_features(feat_dirs, m, d)
            if X is None:
                C.log("  skip %s | %s (missing)" % (m, d))
                continue
            N = X.shape[0]
            if N > args.max_samples:
                idx = rng.choice(N, args.max_samples, replace=False)
                Xs = X[idx]
            else:
                Xs = X
            del X

            # main grid
            prof = profile_at(Xs, K_MAIN)
            LC, H, SD = C.sep_metrics(prof, n_low=N_LOW)
            main_rows.append({"model": m, "dataset": d, "group": C.model_group(m),
                              "K": K_MAIN, "n_low": N_LOW,
                              "n_samples": int(Xs.shape[0]), "seed": args.seed,
                              "LC": "%.4f" % LC, "H_spec": "%.4f" % H,
                              "SD": "%.4f" % SD,
                              "D": int(Xs.shape[1])})

            # K sweep
            for K in K_SWEEP:
                pr = profile_at(Xs, K=K)
                lc, hh, sd = C.sep_metrics(pr, n_low=N_LOW)
                sweep_rows.append({"model": m, "dataset": d, "K": K,
                                   "LC": "%.4f" % lc, "H_spec": "%.4f" % hh,
                                   "SD": "%.4f" % sd})

            # permutation + DC checks
            lc_p, h_p = [], []
            for _ in range(args.n_perm):
                pr = profile_at(Xs[:, rng.permutation(Xs.shape[1])], K=K_MAIN)
                a, b, _ = C.sep_metrics(pr, n_low=N_LOW)
                lc_p.append(a)
                h_p.append(b)
            # DC removal: zero the zero-frequency coefficient before binning
            Pdc = np.zeros((Xs.shape[0], K_MAIN))
            for n in range(Xs.shape[0]):
                F = np.fft.fft(Xs[n])
                F[0] = 0.0
                e = np.abs(F) ** 2
                e = e[: Xs.shape[1] // 2 + 1]
                L = len(e)
                idx = np.arange(L, dtype=float)
                bins = np.logspace(np.log10(1.0), np.log10(float(L - 1) + 1.0), K_MAIN + 1)
                bins[0] = 0.0
                for k in range(K_MAIN):
                    mask = (idx >= bins[k]) & (idx < bins[k + 1])
                    if mask.sum() > 0:
                        Pdc[n, k] = e[mask].mean()
            pdc = Pdc.mean(axis=0)
            pdc = pdc / pdc.sum()
            lc_dc, h_dc, _ = C.sep_metrics(pdc, n_low=N_LOW)
            dc_energy = float(np.abs(np.fft.fft(Xs[0]))[0] ** 2)
            check_rows.append({"model": m, "dataset": d, "K": K_MAIN,
                               "LC": "%.4f" % LC,
                               "LC_perm_mean": "%.4f" % float(np.mean(lc_p)),
                               "LC_perm_sd": "%.4f" % float(np.std(lc_p, ddof=1)),
                               "H_spec": "%.4f" % H,
                               "H_spec_noDC": "%.4f" % h_dc,
                               "LC_noDC": "%.4f" % lc_dc,
                               "DC_energy_sample0": "%.3f" % dc_energy,
                               "n_perm": args.n_perm})
            C.log("  SEP %s | %s  LC=%.3f H=%.3f (perm %.3f+-%.3f)"
                  % (m, d, LC, H, float(np.mean(lc_p)), float(np.std(lc_p, ddof=1))))

    C.write_csv(os.path.join(args.out, "R07_sep.csv"), main_rows)
    C.write_csv(os.path.join(args.out, "R08_sep_sweep.csv"), sweep_rows)
    C.write_csv(os.path.join(args.out, "R09_sep_checks.csv"), check_rows)

    # group means at K=10
    grp = {}
    for r in main_rows:
        grp.setdefault(r["group"], []).append(r)
    grows = []
    for g in C.GROUP_ORDER:
        if g not in grp:
            continue
        sel = grp[g]
        out = {"group": g, "N": len(sel)}
        for k in ("LC", "H_spec", "SD"):
            v = np.array([float(x[k]) for x in sel])
            out[k] = "%.3f" % v.mean()
        grows.append(out)
    C.write_csv(os.path.join(args.out, "R07b_sep_group.csv"), grows)

    C.log("step2 done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
