# Data Preparation

The repository ships code only. No dataset, no extracted feature cache and no
intermediate table is committed, because the full working set is 3.6 GB and most
of it is derived. This document lists what has to be placed on disk before a
pipeline stage can run.

## 1. Path configuration

All input and output locations come from environment variables. The defaults
point inside the repository, so a fresh clone works for a smoke test without any
configuration.

| Variable | Default | Content |
| --- | --- | --- |
| `MLLM_DATA_ROOT` | `<repo>/data` | Scene-classification images and detection crops |
| `MLLM_DET_DATA_ROOT` | `<repo>/data` | Root of the detection crop cache |
| `MLLM_MODEL_CACHE` | `<repo>/model_cache` | Hugging Face and `torch.hub` download cache |
| `MLLM_WEIGHTS_DIR` | `<repo>/model_cache/checkpoints` | Locally stored pre-trained checkpoints |
| `MLLM_RESULT_DIR` | `<repo>/results` | Feature caches, tables and figures written by the pipeline |
| `MLLM_PAPER_DATA` | `<repo>/paper_data` | Curated table inputs used by the manuscript-figure scripts |
| `MLLM_MANUSCRIPT` | `<repo>/manuscript` | LaTeX manuscript tree, used only when regenerating figure PDFs into the paper folder |

Example for a Linux server.

```bash
export MLLM_DATA_ROOT=/data/rs-benchmarks
export MLLM_MODEL_CACHE=/data/hf-cache
export MLLM_RESULT_DIR=/data/rs-eval-results
```

## 2. Evaluation datasets

All datasets are public remote-sensing benchmarks. Expected directory names are
declared in `utils/config.py` as `CLS_IMAGE_NAMES`, `DET_CROP_IMAGE_NAMES` and
`NATURAL_IMAGE_NAMES`.

Scene classification with image-level labels: `AID`, `UCMerced_LandUse`,
`HelloRS32`, `Million_AID`, `MLRSNetDataset`, `NWPU-RESISC45`.

Object detection with bounding boxes, cropped to 224 x 224 objects: `UAVDT`,
`VisDrone2019-DET`, `DOTA-v2.0`, `NWPU_VHR-10`, `RSOD`, `TGRS-HRRSD`.

Natural-scene reference: `ImageNet1K_val`.

Detection crops are written under `MLLM_DET_DATA_ROOT` by
`07_Step1_VFM_detection_extraction_features.py` before object-level analysis runs.

## 3. Curated manuscript tables

The figure and table scripts under `figures_code/` consume a small set of
hand-curated tables that were exported during manuscript preparation. These files
are not distributed with the code. They must be exported from the working
manuscript project and renamed as follows, then placed in `MLLM_PAPER_DATA`.

| Original file name | Name expected by the code |
| --- | --- |
| `表7 范式×域分组PCA指标均值-a.xlsx` | `T07_paradigm_domain_pca_mean_a.xlsx` |
| `表7 范式×域分组PCA指标均值-b.csv` | `T07_paradigm_domain_pca_mean_b.csv` |
| `表12 clustering_metrics_results.csv` | `T12_clustering_metrics_results.csv` |
| `表12 clustering_metrics_results_new.csv` | `T12_clustering_metrics_results_new.csv` |
| `表12 fisher_metrics_summary_所有结果.csv` | `T12_fisher_metrics_summary_all.csv` |
| `表12 kNN_metrics_summary.csv` | `T12_kNN_metrics_summary.csv` |
| `表13 kNN_metrics_summary.csv` | `T13_kNN_metrics_summary.csv` |
| `表15 retrieval_evaluation_results.csv` | `T15_retrieval_evaluation_results.csv` |
| `多数据集PCA方差-MMD汇总表.csv` | `multi_dataset_pca_var_mmd_summary.csv` |
| `fisher_metrics_summary_所有结果.csv` | `fisher_metrics_summary_all.csv` |

Two further files keep their original English names and need no rename:
`feature_space_metrics_summary_per_model.csv` and
`fig8_layer_depth_effect_analysis.csv`.

The supporting-material tables under `supporting_materials/tables/` are already
named `S10_*`, `S11_*`, `S12_*`, `S13_*` and `H_var_*`. Point `MLLM_MANUSCRIPT`
at the manuscript root if a script reads them directly.

## 4. Pre-trained weights

Weights are downloaded at first use from Hugging Face or the original release
repository. Models that need a manual checkpoint drop them under
`MLLM_WEIGHTS_DIR` with the file names referenced in `utils/config.py`
(`GFM/gfm.pth`, `MTP/last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth`,
`SatMAEPP/checkpoint_ViT-L_pretrain_fmow_sentinel.pth`,
`satlas/sentinel2_swinb_mi_rgb.pth`).

## 5. Order of execution

Stage 1 writes feature caches into `MLLM_RESULT_DIR/cache/`. Every later stage
reads those caches, so a stage can be re-run in isolation once its cache exists.
A stage that reports `AUTHOR_INPUT_NEEDED` is missing one of the curated tables
in section 3, not a code path.
