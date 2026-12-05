# Frozen-Feature Geometry and Downstream Utility of Pre-trained Vision Backbones

Official code for the paper:

> **Frozen-Feature Geometry and Downstream Utility of Pre-trained Vision Backbones for Remote Sensing: A Descriptive Benchmark Study**
This repository implements a **four-layer frozen-feature evaluation framework** that characterizes the feature-space geometry, representational relationships, frozen downstream functionality, and layer-wise evolution of **32 pre-trained vision backbones** across **12 remote sensing (RS) datasets**, **without updating any backbone parameter**.

The paper reframes backbone selection in RS as a **feature-quality attribution** problem and shows that, once model-family clustering is accounted for, between-paradigm and between-domain differences in variance-concentration structure are not statistically significant. The study is descriptive: associations are reported as within-sample rank statistics, and no causal effect is estimated.

## Table of Contents

- [Key Findings](#key-findings)
- [Repository Layout](#repository-layout)
- [Requirements & Installation](#requirements--installation)
- [Data Preparation](#data-preparation)
- [Pipeline Overview](#pipeline-overview)
  - [Stage 1 — Feature Extraction](#stage-1--feature-extraction)
  - [Stage 2 — Feature-Space Geometric Analysis](#stage-2--feature-space-geometric-analysis)
  - [Stage 3 — Representation-Relationship Analysis (CKA)](#stage-3--representation-relationship-analysis-cka)
  - [Stage 4 — Frozen-Feature Downstream Validation](#stage-4--frozen-feature-downstream-validation)
  - [Stage 5 — Layer-wise Evolution Analysis](#stage-5--layer-wise-evolution-analysis)
  - [Stage 6 — Statistical Verification](#stage-6--statistical-verification)
  - [Stage 7 — Paper Figures & Tables](#stage-7--paper-figures--tables)
- [Projection-Retention & Spectral Analysis](#projection-retention--spectral-analysis)
- [Customizing Models & Datasets](#customizing-models--datasets)
- [Citation](#citation)

## Key Findings

1. **Family-dominant variance.** After accounting for model-family clustering, between-paradigm differences in variance-concentration metrics (`R1`, `R3`, `Rmean`) do not reach statistical significance; model-family identity dominates feature-space variance. Paradigm/domain effects should be read as **conditional** rather than absolute.
2. **`Hvar` and partially fine-tuned accuracy.** Computed with the $H_{\mathrm{var}}$ definition of the paper, PCA variance entropy is negatively associated with independently measured partially fine-tuned top-1 accuracy (Spearman `ρ = −0.74`, `p = 0.001`, `n = 16`); the per-dataset values are `−0.88` (`p = 0.004`) and `−0.79` (`p = 0.021`). The association is a within-sample rank statistic and is reported as exploratory.
3. **Spectral concentration preserved by RS-specialized models.** Models such as GFM and MTP concentrate variance onto a few dominant directions (`R̄3 > 0.58`) yet retain object-level discriminability, degrading mainly the scene-layout dimension.
4. **Layer-wise divergence.** `R3` of DINOv3-ViT-B follows a V-shaped trajectory with depth, while GFM/MTP degrade monotonically — localizing the divergence to the deep layers and motivating differentiated fine-tuning hypotheses.

## Repository Layout

```
.
├── 00_Step1_*_extraction_features*.py   # Stage 1: VFM feature extraction (cls/det, single/multi-scale)
├── 04_Step1_Frequency_spectrum_analysis.py      # Spectral energy profile (SEP) analysis
├── 04_Step2_Scene_complexity_analysis.py        # Scene-complexity analysis
├── 05_Step{2,3,4}_*                          # Stage 2: cross-dataset PCA, MMD, PC50/R1R3, feature-space indicators
├── 06_Step{1,2,3}_CKA_*                      # Stage 3: CKA dataset/model analysis
├── 07_Step1_K-means_clustering_analysis.py      # Stage 4: clustering (NMI/ARI/silhouette)
├── 07_Step2_*_K-NN_* / _Linear_detection_*     # Stage 4: k-NN / linear probing
├── 07_Step3_*_object_*                        # Stage 4: object-level Fisher probe & separability
├── 07_Step4_*_retrieval*                      # Stage 4: object-level image retrieval evaluation
├── 08_Step{1,2,3}_*                          # Stage 5: layer-depth effect, attention, cross-model CKA
├── 09_Step*_*                               # Stage 6: Spearman correlation, mixed-effects, mediation,
│                                              #           mutual information, Wilcoxon, domain-gap quantification
├── 10_Step*_*                                # Stage 6: domain-taxonomy/contamination audits, MINE estimator,
│                                              #           dual mediation, cross-tool validation, external validity
├── 11_fig*_*.py                              # Paper figures (Fig 3–14)
├── 11_tab*_*.py                              # Paper tables
├── 99_MLLM_Evaluation_*.py                   # MLLM/VLFM zero-shot evaluation
├── P1_Step1_*_*                              # Image-attribute extraction & VFM/VLFM evaluation classification
├── X11_* / X05_* / X10_*                     # Working/exploratory paper-figure & analysis variants
├── models/                                    # Model loading & feature-extraction wrappers
│   ├── huggingface_model.py / torch_model.py / open_clip_model.py / qwen_model.py
│   └── hypersigma/ satlaspretrain_models/
├── libraries/                                 # Vendored third-party model code (RSP, MTP, SelectiveMAE, SatMAE-PP)
├── utils/                                     # Shared utilities
│   ├── config.py        # Config: model registry, datasets, paths, palette
│   ├── palette.py       # Unified journal-style color palette
│   ├── feature_extraction.py / feature_attention_extraction.py
│   ├── pca_tools.py / math_tools.py / evaluation_metrics.py
│   ├── data_loader.py / downstream_tools.py / visual_tools.py / saver.py / abbrev.py
├── example/                                    # Per-model usage demos
├── reproduce/                                 # Independent verification packages
│   ├── 01_extraction_audit/                   # Which archived features were unusable, and why
│   ├── 02_metric_recompute/                   # Recompute every headline metric from cached features
│   ├── 03_pipeline_rebuild/                   # Rebuild the aggregation chain from raw caches
│   ├── 04_stats_and_tables/                   # Statistical tests and table assembly
│   ├── 05_source_context_readout/             # Source-context readout checks
│   ├── 06_protocol_sensitivity/               # Protocol sensitivity, sequence-masked retrieval
│   ├── 07_uavdt_four_condition/               # UAVDT four-condition replication
│   └── 08_cross_dataset_controls/             # Cross-dataset control analyses
├── docs/DATA_PREPARATION.md                   # Inputs, environment variables, table-file naming
├── THIRD_PARTY_NOTICES.md                     # Provenance and licence of vendored code
├── requirements.txt
└── README.md
```

## Requirements & Installation

The paper environment is **Python 3.12 / CUDA 12.4**, with `torch 2.4.1` and
`torchvision 0.19.1`. Reproduce it exactly with

```bash
conda env create -f environment-paper.yml
```

`environment-paper.yml` is the reference environment and is what every reported
number was produced on. `requirements.txt` serves a different purpose: it pins a
security-maintained torch baseline for users who only need the pipeline to run,
because the 2.4.1 wheel no longer receives security fixes. The API surface used
here is the same across those releases.

```bash
# (Recommended) Create and activate a conda environment
conda create -n rs-eval python=3.12 -y
conda activate rs-eval

# Install torch first, choosing the wheel that matches your driver
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install the remaining dependencies
pip install -r requirements.txt
```

No absolute path is hard-coded anywhere in the code base. Every input and output
location is resolved from an environment variable and falls back to a directory
inside the repository, so a fresh clone runs without configuration. The complete
list, together with the naming convention for the curated table files, is in
`docs/DATA_PREPARATION.md`.

Pre-trained model weights (DINOv3, SelectiveMAE, RSP, GFM, MTP, SatMAE-PP,
SatlasPretrain, ...) are downloaded at first use from Hugging Face or the original
release page. They are never committed to the repository.

## Data Preparation

All evaluation datasets are public RS benchmarks and are not redistributed here.
Point `MLLM_DATA_ROOT` at the directory that holds them; the expected sub-directory
names are declared in `utils/config.py` as `CLS_IMAGE_NAMES`,
`DET_CROP_IMAGE_NAMES` and `NATURAL_IMAGE_NAMES`. The full preparation procedure,
including the naming convention for the curated table files, is in
`docs/DATA_PREPARATION.md`.

- **Scene-classification datasets (image-level labels):** `AID`, `Million-AID`, `NWPU-RESISC45`, `MLRSNet`, `UCMerced`, `HelloRS32` (`CLS_IMAGE_NAMES`).
- **Object-detection datasets (bounding-box annotations):** `RSOD`, `TGRS-HRRSD`, `DOTA-v2.0`, `NWPU-VHR-10`, `UAVDT`, `VisDrone2019-DET` (`DET_CROP_IMAGE_NAMES`, cropped objects resized to 224×224).
- **Natural-scene reference:** `ImageNet1K_val` (`NATURAL_IMAGE_NAMES`).

## Pipeline Overview

Run the scripts in the following order. Results are written under `Config.RESULT_DIR` (caches under `cache/`, tables & figures under `results/`).

### Stage 1: Feature Extraction

Extract frozen image-level (and, for layer-wise analysis, intermediate patch-token) features from every backbone on every dataset.

```bash
python 00_Step1_VFM_classification_extraction_features.py
python 00_Step1_VFM_classification_extraction_multi_scale_features.py
python 00_Step1_VFM_detection_extraction_features.py
python 00_Step1_VFM_detection_extraction_multi_scale_features.py
```

### Stage 2: Feature-Space Geometric Analysis

PCA variance distribution (`R1`, `R3`, `Hvar`, `Rmean`), cross-dataset alignment (MMD / Fréchet distance), and spectral analysis.

```bash
python 04_Step1_Frequency_spectrum_analysis.py
python 04_Step2_Scene_complexity_analysis.py
python 05_Step2_cross_dataset_PCA_comparison.py
python 05_Step3_PCA_MMD_visiualization.py
python 05_Step3_PCA_PC50_visiualization.py
python 05_Step3_PCA_R1R3_visiualization.py
python 05_Step4_PCA_cross_dataset_MMD_alignment_result.py
python 05_Step4_PCA_cross_dataset_R1R3_result.py
python 05_Step4_PCA_feature_space_indicators_result.py
```

### Stage 3: Representation-Relationship Analysis (CKA)

Cross-model / cross-dataset centered kernel alignment (CKA), aggregated into paradigm×domain block means.

```bash
python 06_Step1_CKA_dataset_feature_space_analysis_GPU.py
python 06_Step2_CKA_model_feature_space_analysis_GPU.py
python 06_Step3_CKA_mean_across_datasets_for_each_model.py
```

### Stage 4: Frozen-Feature Downstream Validation

Clustering, k-NN classification, linear probing, object-level Fisher discriminant probe, and image retrieval — all with **frozen features** (no task-head parameters).

```bash
python 07_Step1_K-means_clustering_analysis.py
python 07_Step2_01_K-NN_non_parametric_feature_discriminability.py
python 07_Step2_02_Linear_detection_fine-tuning_verification.py
python 07_Step3_01_object_feature_separability_calculation.py
python 07_Step3_02_object_K-NN_classification.py
python 07_Step4_01_object_feature_extraction_by_VFM_merge.py
python 07_Step4_02_image_retrieval_evaluation.py
```

### Stage 5: Layer-wise Evolution Analysis

Normalized-depth trajectories of `R3`, k-NN, and NMI; cross-model layer-wise CKA; attention-pattern analysis.

```bash
python 08_Step1_layer_depth_effect_analysis.py
python 08_Step2_attention_pattern_analysis.py
python 08_Step3_CKA_cross_model_interlayer_analysis.py
```

### Stage 6: Statistical Verification

Spearman rank correlations, family-block bootstrap / permutation, Cohen's `d` effect sizes, mixed-effects models, mutual-information decomposition (MINE), Wilcoxon signed-rank tests, mediation analysis, and external validity against fine-tuned accuracy.

```bash
python 09_Step0_general_data_preparation.py
python 09_Step1_spearman_rank_correlation_analysis.py
python 09_Step2_0_Mixed_Effects_Model_Reanalysis.py
python 09_Step2_1_cohens_d_effect_size.py
python 09_Step2_2_Analysis_of_feature_quality_intermediary.py
python 09_Step3_01_mutual_information.py
python 09_Step3_02_mutual_information.py
python 09_Step4_wilcoxon_signed_rank_test.py
python 09_Step5_UAV_domain_gap_quantification.py
python 10_Step0a_domain_taxonomy_audit.py
python 10_Step0b_contamination_audit.py
python 10_Step1_sep_spectral_analysis.py
python 10_Step1b_sep_k_sensitivity.py
python 10_Step1c_hvar_dimension_control.py
python 10_Step2_mine_estimator.py
python 10_Step2b_mine_ablation.py
python 10_Step2d_projection_retention_redesign.py
python 10_Step3_dual_mediation_analysis.py
python 10_Step4_cross_tool_validation.py
python 10_Step4b_mixed_effects_formal.py
python 10_Step4c_cluster_permutation.py
python 10_Step5_external_validity_finetune.py
```

### Stage 7: Paper Figures & Tables

```bash
python 11_fig3_Double_index_scatter_plot_of_MMD2_and_R3.py
python 11_fig4_Cross_model_CKA_Matrix_Block_Mean.py
python 11_fig5_Cluster_NMI_and_ARI_grouped_by_paradigm_and_domain_picture.py
python 11_fig5_Fisher_discriminant_ratio_picture.py
python 11_fig5_K_NN_group_mapping_classification_picture.py
python 11_fig5_K_NN_Top1_classification_picture.py
python 11_fig7_Panoramic_View_of_Object_Retrieval_Degradation_picture.py
python 11_fig8_Layer_by_layer_k_NN_evolution_curve_picture.py
python 11_fig14_causal_mediation_analysis.py
python 11_tab6_Paradigm_Domain_Grouping_PCA_Indicator_Mean.py
python 11_tab12_Cluster_NMI_and_ARI_grouped_by_paradigm_and_domain.py
```

## Projection-Retention & Spectral Analysis

Cross-cutting complements to the four layers:

- **Spectral energy profile (SEP):** a 1D-FFT along the feature-coordinate axis characterizing the smoothness of feature-space energy distribution (`LC`, `Hspec`, `Dspec`).
- **PCA projection-retention analysis:** variance retention `R2` after projecting features onto the top-64 PCA directions, with a Gaussian projection-retention proxy `Igauss` and noise-injected MINE estimation.

## Customizing Models & Datasets

All evaluated models, paradigms, domains, and datasets are declared centrally in `utils/config.py`:

- `Config.VFM_MODELS` — backbone registry (name → model id, feature layers `out_indices`, `paradigm`, `domain`, `attention_pattern`).
- `Config.GROUP_MAPPING` — model → paradigm×domain group label (e.g., `SS-Disc(N)`, `MIM(RS)`, `Sup(RS-MTP)`).
- `Config.CLS_IMAGE_NAMES` / `DET_CROP_IMAGE_NAMES` / `NATURAL_IMAGE_NAMES` — dataset lists.
- `Config.VLFM_MODELS` — optional vision-language foundation models for zero-shot evaluation (see `99_MLLM_Evaluation_*.py`, `P1_Step1_B_VLFM_evaluation_classification.py`).

To add a backbone, register it in `VFM_MODELS` and `GROUP_MAPPING`, then re-run Stage 1 feature extraction.

## Citation

If you find this code useful in your research, please consider citing the paper:

```bibtex
@article{lu2026frozenfeature,
  title   = {Frozen-Feature Geometry and Downstream Utility of Pre-trained Vision
             Backbones for Remote Sensing: A Descriptive Benchmark Study},
  author  = {Lu, Wanjie and Niu, Chaoyang and Li, Yuanli and Wang, Zhen and Liu, Wei},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  year    = {2026}
}
```

## License

The code is provided for research purposes. Third-party model code under `libraries/` and `models/` retains its own licenses. Model weights are publicly available from Hugging Face and official GitHub repositories; all datasets are public benchmarks.
