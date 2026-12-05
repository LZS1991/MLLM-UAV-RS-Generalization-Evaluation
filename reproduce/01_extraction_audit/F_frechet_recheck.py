"""
F_frechet_recheck.py
Recompute the per-model mean squared Frechet distance for GFM_SwinB under the
protocol stated in the manuscript, on BOTH the archived and the repaired
feature sets, so that (a) the implementation can be validated against the
archived value 2087.16 and (b) the new value can be compared with the 278.0
that the current main text reports.

Protocol (manuscript Sec. 3.2):
  - per-dimension mean/std estimated on the POOLED matrix of the two datasets
  - std is the population std (ddof = 0)
  - covariance matrices use ddof = 1
  - d2 = ||mu_A - mu_B||^2 + Tr(Sigma_A + Sigma_B - 2 (Sigma_A^1/2 Sigma_B Sigma_A^1/2)^1/2)
  - no subsampling; mean over all 15 unordered pairs of the six datasets
"""
import os
import sys
import json
import itertools
import numpy as np

ROOT = r"G:\02_PaperData\20251102_MLLMGeneralizationEvaluation\00_Result\cache"
ARCH = os.path.join(ROOT, "00_Step1_VFM_classification_extraction_features")
REPA = os.path.join(ROOT, "00_Step1_VFM_classification_extraction_features_repaired")

DATASETS = ["AID", "HelloRS32", "Million_AID", "MLRSNetDataset",
            "NWPU-RESISC45", "UCMerced_LandUse"]


def load(model, ds, repaired):
    base = REPA if repaired else ARCH
    p = os.path.join(base, f"{model}_{ds}_feat.npy")
    if not os.path.exists(p):
        return None
    X = np.load(p)
    if X.ndim > 2:
        X = X.reshape(X.shape[0], -1)
    return np.asarray(X, dtype=np.float64)


def frechet_pair(ZA, ZB):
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


def run(model, repaired):
    feats = {}
    for ds in DATASETS:
        X = load(model, ds, repaired)
        if X is None:
            print(f"  [skip] {model} {ds}: missing", flush=True)
            continue
        feats[ds] = X
        print(f"  [load] {model} {ds} {X.shape}", flush=True)
    if len(feats) < 2:
        return None
    rows = []
    for a, b in itertools.combinations(sorted(feats), 2):
        XA, XB = feats[a], feats[b]
        pooled = np.vstack([XA, XB])
        mu = pooled.mean(axis=0)
        sd = pooled.std(axis=0, ddof=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        ZA = (XA - mu) / sd
        ZB = (XB - mu) / sd
        del pooled
        mt, ct = frechet_pair(ZA, ZB)
        del ZA, ZB
        rows.append(dict(pair=f"{a}_vs_{b}", mean_term=mt, cov_term=ct,
                         d2=mt + ct, nA=int(XA.shape[0]), nB=int(XB.shape[0])))
        print(f"  {model} {a} vs {b}: d2={mt + ct:.3f} "
              f"(mean {mt:.3f} + cov {ct:.3f})", flush=True)
    out = dict(model=model, repaired=repaired, n_pairs=len(rows), pairs=rows)
    return out


if __name__ == "__main__":
    res = []
    for model in ["GFM_SwinB"]:
        for rep in [False, True]:
            print(f"\n=== {model} repaired={rep} ===", flush=True)
            r = run(model, rep)
            if r:
                d2 = np.array([p["d2"] for p in r["pairs"]])
                mt = np.array([p["mean_term"] for p in r["pairs"]])
                ct = np.array([p["cov_term"] for p in r["pairs"]])
                r["mean_d2"] = float(d2.mean())
                r["mean_mean_term"] = float(mt.mean())
                r["mean_cov_term"] = float(ct.mean())
                r["mean_term_share"] = float(mt.sum() / d2.sum())
                print(f"  -> mean d2 = {r['mean_d2']:.4f} "
                      f"(mean term {r['mean_mean_term']:.3f}, "
                      f"cov term {r['mean_cov_term']:.3f}, "
                      f"mean share {r['mean_term_share']:.3f})", flush=True)
                res.append(r)
    dst = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "..", "revision_out", "F_frechet_recheck.json")
    with open(os.path.abspath(dst), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("\nwritten:", os.path.abspath(dst))
