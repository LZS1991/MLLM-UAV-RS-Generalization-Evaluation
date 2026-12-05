# -*- coding: utf-8 -*-
"""s0: freeze the corrected feature release and record its provenance.

Outputs
-------
R00_release_manifest.csv   one row per model x dataset cell (192 rows)
R00_release_status.md      human-readable statement of what is and is not
                           present on this machine
R00_release_sha1.json      sha1 of every resolved feature file
"""
from __future__ import annotations

import json
import os

import numpy as np

import common as C


def main():
    C.log("s0 start")
    if not C.CACHE or not os.path.isdir(C.CACHE):
        raise C.SkipStep(
            "the feature cache is not on this machine; this step reads the raw "
            "feature matrices.\n" + C.search_report())

    rows = []
    for m in C.MODELS:
        for d in C.CLS_DATASETS:
            p, src = C.resolve(m, d)
            if p is None:
                rows.append({"model": m, "dataset": d, "status": "missing",
                             "source": "none", "n": "", "d_feat": "",
                             "sha1_12": "", "path": ""})
                continue
            head = np.load(p, mmap_mode="r")
            rows.append({
                "model": m, "dataset": d, "status": "ok", "source": src,
                "n": int(head.shape[0]), "d_feat": int(head.shape[1]),
                "sha1_12": C.sha1_12(p), "path": p,
            })
    C.write_csv(os.path.join(C.OUT, "R00_release_manifest.csv"), rows)

    corr = [r for r in rows if r["source"] == "repaired"]
    arch = [r for r in rows if r["source"] == "archived"]
    miss = [r for r in rows if r["status"] == "missing"]
    C.write_json(os.path.join(C.OUT, "R00_release_sha1.json"), {
        "corrected": {("%s|%s" % (r["model"], r["dataset"])): r["sha1_12"]
                      for r in corr},
        "n_corrected": len(corr),
        "n_archived": len(arch),
        "n_missing": len(miss),
        "data_root": C.DATA_ROOT,
    })

    absent = [r for r in C.CORRECTED_CELLS if C.resolve(*r)[1] != "repaired"]
    lines = []
    lines.append("# Corrected feature release: provenance record\n")
    lines.append("Data root probed on this machine: `%s`\n" % C.DATA_ROOT)
    lines.append("| item | value |")
    lines.append("|---|---|")
    lines.append("| model x dataset cells expected | %d |" % (32 * 6))
    lines.append("| cells resolved | %d |" % (len(rows) - len(miss)))
    lines.append("| cells from the corrected cache | **%d** |" % len(corr))
    lines.append("| cells from the archived cache | %d |" % len(arch))
    lines.append("| corrected cells absent on this machine | **%d** |" % len(absent))
    lines.append("")
    lines.append("## Which checkpoints carry corrected features\n")
    lines.append("| checkpoint | corrected cells | datasets covered |")
    lines.append("|---|---|---|")
    for m in C.REPAIRED:
        ds = [d for d in C.CLS_DATASETS if C.resolve(m, d)[1] == "repaired"]
        lines.append("| %s | %d / 6 | %s |" % (m, len(ds), ", ".join(ds) or "-"))
    lines.append("")
    if absent:
        lines.append("## Corrected cells that are absent from this machine\n")
        lines.append("These cells exist in the 2026-11-15 recomputation but the "
                     "repaired feature file is not in the local cache.  Any "
                     "analysis that would need to re-read them cannot be run "
                     "here; only the products already derived from them "
                     "(`03_pipeline_rebuild_out/`) are available.\n")
        for m, d in absent:
            lines.append("- `%s` / `%s`" % (m, d))
        lines.append("")
    lines.append("## Consequence for the manuscript\n")
    lines.append("Every table whose inputs are the *derived* per-model products "
                 "of the corrected release can be regenerated.  Anything that "
                 "would require re-extracting features (object-crop metrics and "
                 "layer-wise trajectories for the three corrected checkpoints) "
                 "cannot be regenerated on this machine and is marked as "
                 "superseded rather than reported as a current finding.")
    C.write_text(os.path.join(C.OUT, "R00_release_status.md"), "\n".join(lines) + "\n")
    C.log("  corrected=%d archived=%d missing=%d absent=%d"
          % (len(corr), len(arch), len(miss), len(absent)))
    C.log("s0 done")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
