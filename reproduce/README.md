# reproduce: release reproduction pipeline

Each directory is one station of the analysis chain. The number is the order in which the station is built; the name says what the station establishes. Every directory holds its scripts, and the matching `<name>_out/` directory holds the artefacts that station produced, so a result can be traced back to the code that wrote it without consulting a revision log.

## Stations

| # | Directory | What it establishes | Entry point | Outputs |
|---|---|---|---|---|
| 01 | `01_extraction_audit` | Forensic audit of the features: loader value-level check, re-extraction into `*_repaired`, post-re-extraction metric delta and determinism, preprocessing and readout sensitivity, Fréchet recheck | `run_all.py` | `revision_out/` |
| 02 | `02_metric_recompute` | Recomputes the published aggregate metrics on the repaired features: official $k$-NN, CKA, unified Fréchet, ICC and Type-II shares, Path-$a$, downstream metrics, $R_{\mathrm{mean}}$, repaired SEP, Fréchet decomposition | `run_all.py` | `02_metric_recompute_out/` |
| 03 | `03_pipeline_rebuild` | End-to-end rebuild on the repaired features, from feature inventory to the aggregated report; it is the code and data prerequisite of station 04, which imports its `common.py` | `run_all.py`, `run_official.py` | `03_pipeline_rebuild_out/` |
| 04 | `04_stats_and_tables` | Statistical re-analysis and table synchronisation: release manifest and hashes, Fréchet standardisation robustness, normalised geometry, variance shares, model-level association, object-retrieval baselines, grouped-split metadata, CKA centring, printed-value audit, table application | `run_all.py` | `04_stats_and_tables_out/` |
| 05 | `05_source_context_readout` | Three protocol probes: source and series masking in retrieval, the context-window and centre-crop controls, and the readout and token-structure audit, including the masked-autoencoder re-extraction | `run_all.py` | `05_source_context_readout_out/` |
| 06 | `06_protocol_sensitivity` | Main result plus its sensitivity envelope: series-masked retrieval (main-text Table 10), readout manifest, four variance specifications, association robustness, overlap-grouped scene split and class-aligned transfer (Table 13 / S37), crop-to-task link | `run_all.py` | `06_protocol_sensitivity_out/` |
| 07 | `07_uavdt_four_condition` | UAVDT four-condition contrast (`none` / `series` / `rand_class_matched` / `rand_equal_size`, main-text Table 6), scene-grouped table, readout token audit, effective-count ledger, report | `run_all.py` | `07_uavdt_four_condition_out/` |
| 08 | `08_cross_dataset_controls` | Cross-dataset controls: VisDrone three-condition check, per-series decomposition of the UAVDT masking difference (S38), seven-group inventory, report | `run_all.py` | `08_cross_dataset_controls_out/` |

## Running a station

```bash
python reproduce/06_protocol_sensitivity/run_all.py
```

The station numbers follow the build order, which happens to be a valid topological order of the dependency graph:

```
01 → 02        (02 imports 01's common.py; may also read 01's revision_out/)
01 → 03 → 04   (03 needs the repaired features 01 writes; 04 imports 03's common.py)
06 → 07 → 08   (07 imports 06's modules; 08 imports 07's)
05             independent
```

Running 01→08 in numeric order always works. It is **not** arbitrary: stations 04, 07 and 08 raise `SystemExit` when their upstream directory is absent, and 04 loads station 03's `common.py` as code, so editing 03 changes 04's behaviour.

If you only need to check specific claims, these are the shortest paths:

| Goal | Stations | Tables |
|---|---|---|
| Main claims (masked retrieval, grouped split, per-series) | 06 → 07 → 08 | S37, S38, main-text Tables 6, 10, 13 |
| Rebuilt aggregate tables | 03 → 04 | S12, S13.1, S13.2, S13.4, S13.5, S18b, S20.5 |
| Readout and context-scale controls | 05 (with 06) | S35 |
| Feature-extraction forensics (GPU, hours) | 01 (then 02) | — |

## Paths and overrides

`REPO` inside every script resolves to this directory, which is why each station writes to `<station>_out/` without an argument. The repository root, one level up, is added to `sys.path` as `PROJECT_ROOT` so that `utils/`, `models/` and `libraries/` stay importable and so that scripts at the repository root can be loaded by path.

Output locations can be redirected without editing code:

| Variable | Station |
|---|---|
| `R12_OUT` | 02_metric_recompute |
| `R13_OUT` | 03_pipeline_rebuild |
| `R15_OUT` | 04_stats_and_tables |
| `R17_OUT` | 05_source_context_readout |
| `R19_OUT` | 06_protocol_sensitivity |
| `R20_OUT` | 07_uavdt_four_condition |
| `R21_OUT` | 08_cross_dataset_controls |

## Before you run station 04

Station 04 is not read-only. `s9_apply_tables.py`, `copy_new_tables.py`, `add_s10b.py`, `replace_manifest.py`, `replace_s18b_shares.py`, `patch_upstream.py`, `reset_cache.py`, `drop_defective_object_rows.py`, `rev21_main.py` and `rev21_sm.py` write into the manuscript directory and, for `patch_upstream.py`, into three scripts at the repository root. Run `run_all.py` without `--apply` first, read the printed diff, and point the manuscript path (`R21_MSCRIPTS`) at a copy if you do not want your own files touched.

## Provenance notes

- The numbered order is the build order. Station 03 repeats part of 01 and 02 on purpose: agreement between a station and the rebuild is one of the checks.
- `revision_out/` is written by station 01 and read by station 07's readout-token audit (`E_readout_sensitivity.csv`) and by station 02's PCA join (`C_metrics_new.csv`). It is not produced by any other station and must not be deleted: deleting it makes the station 07 audit emit an empty table, which the current code refuses to do.
- The data files that the supplementary material lists under `tables/release_source/` are copies of artefacts from these stations; the copies are the citable form, not the originals.
