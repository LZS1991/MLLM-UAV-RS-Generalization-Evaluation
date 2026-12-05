# -*- coding: utf-8 -*-
"""s9: regenerate the manuscript-side L3 tables from the frozen release.

The audit in ``s8`` shows that the main text already carries the corrected
clustering and k-NN values for GFM-SwinB, MTP-ViT-B and MTP-ViT-L, whereas the
supplementary tables S13.1 and S13.2 still carry the pre-correction numbers for
those three checkpoints.  This script rebuilds both tables from the per-cell
products ``R14_clustering.csv`` and ``R15_knn.csv``, so that the ranking table
and the headline table report one feature version.

The object-crop tables S13.3 and S13.4 are *not* rebuilt: their inputs are the
object-crop features, which for the three corrected checkpoints predate the
weight-loading correction.  Rebuilding them from those features would produce a
table that looks current but mixes two versions.  ``R05_object_level.md``
records the gate.

Everything is written to ``<out>/apply/`` first.  With ``--apply`` the two files
are copied into the manuscript's table folder after an in-place backup.

Run:  python s9_apply_tables.py            # build apply/, do not touch the paper
      python s9_apply_tables.py --apply    # also overwrite, with .bak
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np

import common as C
import derived as D


def _fmt(mean, sd, dec=4):
    return f"{mean:.{dec}f}±{sd:.{dec}f}"


def build_s131():
    r14 = D.read_csv(D.dpath("R14_clustering.csv"))
    # the previous table is only needed to carry over the ARI spread and to
    # write the change log; on a machine without it the rebuild still runs
    old = {}
    live = C.table_path("S13.1_clustering_metrics.csv")
    # the pre-release backup still carries the archived ARI spread; the live
    # file may already have been rewritten with "n/a" in that column
    for cand in (live + ".bak_20261115_pre_release", live):
        if os.path.isfile(cand):
            old = {r["Model"] + "|" + r["Dataset"]: r for r in D.read_csv(cand)}
            C.log("  previous S13.1 read from %s" % cand)
            break
    else:
        C.log("  note: no previous S13.1 found, ARI spread written as n/a")
    rows = []
    for r in r14:
        key = r["model"] + "|" + r["dataset"]
        prev = old.get(key, {})
        ari_mean = float(r["ARI"])
        ari_sd = None
        if prev and "±" in prev.get("ARI(mean±std)", ""):
            o_mean, o_sd = prev["ARI(mean±std)"].split("±")
            try:
                if abs(float(o_mean) - ari_mean) < 5e-5:
                    ari_sd = float(o_sd)
            except ValueError:
                pass          # an "n/a" spread cannot be carried over
        rows.append({
            "Model": r["model"], "Dataset": r["dataset"],
            "Cluster_Num": int(float(r["n_clusters"])),
            "NMI(mean±std)": _fmt(float(r["NMI"]), float(r["NMI_sd"])),
            "ARI(mean±std)": (_fmt(ari_mean, ari_sd) if ari_sd is not None
                              else f"{ari_mean:.4f}±n/a"),
            "Silhouette(mean±std)": _fmt(float(r["Silhouette"]),
                                         float(r["Sil_sd"] or 0.0)),
        })
    return rows, old


def build_s132():
    r15 = D.read_csv(D.dpath("R15_knn.csv"))
    old = {}
    p_old = C.table_path("S13.2_kNN_metrics_summary.csv")
    if os.path.isfile(p_old):
        old = {(r["Model"], r["Dataset"], int(float(r["k"]))): r
               for r in D.read_csv(p_old)}
    rows = []
    for r in r15:
        k = int(float(r["k"]))
        prev = old.get((r["model"], r["dataset"], k))
        rows.append({
            "Model": r["model"], "Dataset": r["dataset"], "k": k,
            "Top1_mean": round(float(r["Top1_mean"]), 2),
            "Top1_std": round(float(r["Top1_sd"]), 2),
            "Top5_mean": round(float(r["Top5_mean"]), 2),
            "Top5_std": round(float(r["Top5_sd"] or 0.0), 2),
            "Per_class_str": (prev["Per_class_str"] if prev else
                              "recomputed after the weight-loading correction; "
                              "per-class breakdown not archived"),
        })
    return rows, old


def main():
    ap = argparse.ArgumentParser(description="rebuild S13.1 / S13.2 from the release")
    ap.add_argument("--apply", action="store_true",
                    help="copy the rebuilt tables into the manuscript folder")
    args = ap.parse_args()

    C.log("s9 start")
    for f in ("R14_clustering.csv", "R15_knn.csv"):
        if not os.path.isfile(D.dpath(f)):
            raise C.SkipStep("%s is not on this machine.\n%s"
                             % (f, C.search_report()))
    out = os.path.join(C.OUT, "apply")
    C.ensure_dir(out)

    s131, old131 = build_s131()
    s132, old132 = build_s132()
    C.write_csv(os.path.join(out, "S13.1_clustering_metrics.csv"), s131)
    C.write_csv(os.path.join(out, "S13.2_kNN_metrics_summary.csv"), s132)

    # what changed for the three corrected checkpoints
    chg = []
    for r in s131:
        if r["Model"] not in C.REPAIRED:
            continue
        o = old131.get(r["Model"] + "|" + r["Dataset"])
        if not o:
            continue
        for col in ("NMI(mean±std)", "ARI(mean±std)", "Silhouette(mean±std)"):
            chg.append({"table": "S13.1", "model": r["Model"],
                        "dataset": r["Dataset"], "column": col,
                        "old": o[col], "new": r[col]})
    for r in s132:
        if r["Model"] not in C.REPAIRED:
            continue
        o = old132.get((r["Model"], r["Dataset"], r["k"]))
        if not o:
            continue
        chg.append({"table": "S13.2", "model": r["Model"],
                    "dataset": r["Dataset"], "column": "Top1_mean(k=%d)" % r["k"],
                    "old": o["Top1_mean"], "new": r["Top1_mean"]})
    C.write_csv(os.path.join(out, "S13_change_log.csv"), chg)
    C.log("  rebuilt S13.1 (%d rows), S13.2 (%d rows), %d changed cells"
          % (len(s131), len(s132), len(chg)))

    if args.apply:
        failed = []
        for f in ("S13.1_clustering_metrics.csv", "S13.2_kNN_metrics_summary.csv"):
            src = os.path.join(out, f)
            dst = os.path.join(C.PAPER_TABLES, f)
            bak = dst + ".bak_20261115_pre_release"
            if os.path.isfile(dst) and not os.path.isfile(bak):
                shutil.copy2(dst, bak)
            # write, then read back: a copy that reports success but leaves the
            # old bytes in place is exactly the failure this check is for
            shutil.copy2(src, dst)
            same = (os.path.isfile(dst)
                    and C.sha1_12(dst) == C.sha1_12(src))
            if same:
                C.log("  applied %s (sha1 %s verified)" % (f, C.sha1_12(dst)))
            else:
                failed.append(f)
                C.log("  APPLY FAILED for %s: target still differs from %s"
                      % (f, src))
        if failed:
            raise C.SkipStep(
                "could not write into %s (%s). Copy the two files from %s "
                "by hand, or set R15_TABLES to a writable folder."
                % (C.PAPER_TABLES, ", ".join(failed), out))
    C.log("s9 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
