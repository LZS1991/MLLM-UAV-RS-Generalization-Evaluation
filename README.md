# Frozen-feature evaluation of pre-trained vision backbones in remote sensing: Protocol dependence and associations between feature geometry and task performance

Official code for the paper:

> **Frozen-feature evaluation of pre-trained vision backbones in remote sensing: Protocol dependence and associations between feature geometry and task performance**
> Wanjie Lu, Chaoyang Niu, Yuanli Li, Wei Liu, Bao Zhu
> *ISPRS Journal of Photogrammetry and Remote Sensing*

This repository implements **FrozenBench**, a frozen-feature evaluation suite built on a common feature-extraction pipeline. It characterizes the feature-space geometry, representational relationships, and frozen downstream utility of **32 pre-trained vision backbones** from **15 pre-training families** across **12 public remote-sensing (RS) datasets** — six for image-level classification and six for object-crop evaluation — **without updating any backbone parameter and without training any task head in the primary evaluation**.

The suite combines **four analysis modules** with **three paired protocol checks**:

- **L1** — variance spectrum within each image-level benchmark (`R1`, `R3`, `Hvar`, `Rmean`) and the cross-dataset squared Gaussian Fréchet distance;
- **L2** — cross-model centered kernel alignment (CKA) on shared images;
- **L3** — frozen-feature utility: image-level clustering and $k$-NN classification, object-crop distance ratio, and class-based crop retrieval scored against class-frequency-matched chance baselines;
- **L4** — layer-wise evolution of geometry and utility across sampled blocks of selected transformers;
- **Protocol checks** — acquisition-series masking (gallery composition), hash-based grouped splits (image partitioning), and feature-readout sensitivity.

The paper reframes backbone selection in RS as a question that can only be answered together with the evaluation protocol: a frozen-feature score is interpretable only in relation to what the reference set is allowed to share with the query or test set, and geometric descriptors explain only part of the task ordering.

## Table of Contents

- [Key Findings](#key-findings)
- [Repository Layout](#repository-layout)
- [Requirements & Installation](#requirements--installation)
- [Data Preparation](#data-preparation)
- [Pipeline Overview](#pipeline-overview)
  - [Stage 1 — Feature Extraction](#stage-1--feature-extraction)
  - [Stage 2 — Feature-Space Geometric Analysis (L1)](#stage-2--feature-space-geometric-analysis-l1)
  - [Stage 3 — Cross-Model Similarity (L2)](#stage-3--cross-model-similarity-l2)
  - [Stage 4 — Frozen-Feature Downstream Validation (L3)](#stage-4--frozen-feature-downstream-validation-l3)
  - [Stage 5 — Layer-wise Evolution (L4)](#stage-5--layer-wise-evolution-l4)
  - [Stage 6 — Statistical Verification](#stage-6--statistical-verification)
  - [Stage 7 — Paper Figures & Tables](#stage-7--paper-figures--tables)
- [Exploratory Analyses](#exploratory-analyses)
- [Customizing Models & Datasets](#customizing-models--datasets)
- [Citation](#citation)

## Key Findings

1. **Acquisition-series overlap changes object retrieval.** On UAVDT, excluding gallery candidates that share the query's acquisition series reduced mean Recall@1 from **0.851 to 0.397**, while class-matched random deletion of the same number of candidates per class kept it at **0.849** — the 45.2-point difference cannot be attributed to gallery size or class composition. On VisDrone2019-DET the overall drop was only 0.37 points, but it concentrated at **−7.24 points among the 152 affected queries** (5.1% of the query set).
2. **Retrieval needs a chance baseline.** The expected mean average precision under class-frequency-matched random ranking ranged from **0.078 to 0.897** across the six crop datasets; a raw mAP on a strongly imbalanced gallery can represent only a small increment over random ranking, so the excess over the baseline is reported alongside the raw value.
3. **Image partitioning and readout are part of the score.** Hash-based grouped splits changed the seven evaluated group means by at most **2.36 points** (largest single-model loss: SelectiveMAE-ViT-Base-4M, −14.20 points on HelloRS32). The readout alone moved scores by amounts comparable to between-group gaps: MTP-ViT-B's first-patch readout reached 63.11% $k$-NN Top-1 on AID versus 93.02% for the pooled descriptor.
4. **Geometry explains part of the task ordering.** The strongest model-level association links the squared cross-dataset Gaussian Fréchet distance to image-level $k$-NN Top-1 (Spearman **ρ = 0.543**, $n = 32$, 95% family-block interval [+0.212, +0.772]); the dimensionality-controlled partial coefficient is 0.670. `R1`, `R3`, and `Hvar` summarize the same eigenvalue spectrum (rank correlations 0.91 to −0.91) and are nearly uncorrelated with the distance, so concentration and cross-dataset distance are reported as separate descriptors.
5. **Paradigm ordering is conditional.** Variance concentration was measurable on a common scale but did not order the pre-training paradigms stably once model families were resampled as blocks; the collection is descriptive, and associations are reported as within-sample rank statistics.

## Repository Layout

```
.
├── 00_Step1_*_extraction_features*.py    # Stage 1: frozen feature extraction (cls/det, single/multi-scale)
├── 04_Step2_Scene_complexity_analysis.py # Scene-complexity & inter/intra distance-ratio analysis
├── 05_Step4_*.py                         # Stage 2: cross-dataset PCA indicators (MMD, R1/R3, feature-space)
├── 07_Step*_*.py                         # Stage 4: clustering, k-NN, linear probe, object separability & retrieval
├── 08_Step3_CKA_cross_model_interlayer_analysis.py  # Cross-model interlayer CKA
├── 09_Step*_*.py                         # Stage 6: model-level aggregation, mixed-effects, mediation, MI, UAV domain gap
├── 10_*.py                               # Stage 6: domain-taxonomy & contamination audits, Fréchet recompute,
│                                         #           MINE estimator, projection retention, cluster permutation,
│                                         #           external validity (partial fine-tuning)
├── 11_fig14_*.py / 11_tab12_*.py         # Paper mediation figure & clustering table
├── 99_MLLM_Evaluation_*.py               # MLLM zero-shot evaluation (classification / detection / segmentation)
├── P1_Step1_*.py                         # Image-attribute extraction & VFM/VLFM evaluation classification
├── X05_* / X10_*                         # Working/exploratory analysis variants
├── figures_code/                         # Paper figure & table generation (Fig 3–16, Tab 6/12)
│   ├── 04_Step1_Frequency_spectrum_analysis.py   # Spectral energy profile (exploratory)
│   ├── 05_Step2/05_Step3_*.py                    # PCA cross-dataset comparison & visualizations
│   ├── 06_Step*_CKA_*.py                         # Dataset/model-level CKA analyses
│   ├── 08_Step1/08_Step2_*.py                    # Layer-depth effect & attention patterns
│   ├── 09_Step*_*.py                             # Spearman, Cohen's d, mutual information, Wilcoxon
│   ├── 10_Step*_*.py                             # Spectral separation, MINE ablation, dual mediation, cross-tool validation
│   ├── 11_fig*/11_tab6_*.py                      # Paper figures & tables
│   ├── fig09–fig16_*.py                          # Final figure scripts (layer-wise, Hvar, forest, domain effect)
│   └── X11_*.py                                 # Exploratory figure variants
├── models/                               # Model loading & feature-extraction wrappers
│   ├── huggingface_model.py / torch_model.py / open_clip_model.py / qwen_model.py
│   └── hypersigma/ satlaspretrain_models/
├── libraries/                            # Third-party model code (RSP, GFM, MTP, SatMAE-PP, ...)
├── utils/                                # Shared utilities
│   ├── config.py        # Config: model registry, datasets, paths, palette
│   ├── palette.py       # Unified journal-style color palette
│   ├── feature_extraction.py / feature_attention_extraction.py / freeze_backbone.py
│   ├── pca_tools.py / math_tools.py / evaluation_metrics.py
│   ├── data_loader.py / downstream_tools.py / visual_tools.py / saver.py / abbrev.py
│   └── attention_process.py
├── example/                              # Per-model usage demos
├── reproduce/                            # Dated revision pipelines (scripts + outputs)
├── requirements.txt
└── README.md
```

## Requirements & Installation

The environment targets **Python 3.12 / CUDA 12.4** with `torch 2.4.1+cu124` (see `requirements.txt`).

```bash
# (Recommended) Create and activate a conda environment
conda create -n rs-eval python=3.12 -y
conda activate rs-eval

# Install dependencies
pip install -r requirements.txt
```

> **Note on `requirements.txt`:** the `torch` and `faiss` entries reference local wheel paths from the original build machine. When reproducing on another machine, replace them with the PyPI equivalents (`torch==2.4.1+cu124` from the PyTorch index, `faiss-cpu` or `faiss-gpu` as needed) before installing.

The pre-trained model weights (DINOv3, SelectiveMAE, RSP, GFM, MTP, SatMAE-PP, SatlasPretrain, ...) are downloaded from Hugging Face / official GitHub repositories at first use.

> **Windows note:** on the local Windows machine, dataset/model paths default to drive `E:` (override in `utils/config.py`: `DATASET_DIR`, `DET_DATASET_DIR`, `CUSTOM_CACHE_DIR`, `TORCH_WEIGHTS_PATH`, `RESULT_DIR`). On a Linux server they default to `/home/lzs2851/...`. Paths are switched automatically via `os.name`.

## Data Preparation

All evaluation datasets are public RS benchmarks. Configure their root directories in `utils/config.py`:

- **Image-classification datasets (image-level labels, `CLS_IMAGE_NAMES`):** `AID`, `UCMerced_LandUse`, `HelloRS32`, `Million_AID`, `MLRSNetDataset`, `NWPU-RESISC45`.
- **Object-detection datasets (cropped objects resized to 224×224, `DET_CROP_IMAGE_NAMES`):** `UAVDT_COCO_cropped_objects_224`, `VisDrone2019-DET-COCO_cropped_objects_224`, `DOTA-v2.0_cropped_objects_224`, `NWPU_VHR-10_cropped_objects_224`, `RSOD_cropped_objects_224`, `TGRS-HRRSD_cropped_objects_224`.
- **Natural-scene reference (`NATURAL_IMAGE_NAMES`):** `ImageNet1K_val`.

The object-level task begins with a ground-truth box and evaluates crop representation and class retrieval rather than object localization. All 32 backbones enter the image-level analyses; 29 enter the object-crop analyses (GFM-SwinB and the two MTP variants are excluded there because their crop features were not re-extracted after the weight-loading correction).

## Pipeline Overview

Run the scripts in the following order. Results are written under `Config.RESULT_DIR` (feature caches under `cache/`, tables & figures under `results/`).

### Stage 1 — Feature Extraction

Extract frozen image-level features (and, for layer-wise analysis, intermediate patch-token features) from every backbone on every dataset.

```bash
python 00_Step1_VFM_classification_extraction_features.py
python 00_Step1_VFM_classification_extraction_multi_scale_features.py
python 00_Step1_VFM_detection_extraction_features.py
python 00_Step1_VFM_detection_extraction_multi_scale_features.py
```

### Stage 2 — Feature-Space Geometric Analysis (L1)

PCA variance distribution (`R1`, `R3`, `Hvar`, `Rmean`), cross-dataset alignment (MMD / Fréchet distance), and scene-complexity indicators.

```bash
python 04_Step2_Scene_complexity_analysis.py
python 05_Step4_PCA_cross_dataset_MMD_alignment_result.py
python 05_Step4_PCA_cross_dataset_R1R3_result.py
python 05_Step4_PCA_feature_space_indicators_result.py
```

Supplementary PCA comparisons and visualizations live in `figures_code/`:

```bash
python figures_code/05_Step2_cross_dataset_PCA_comparison.py
python figures_code/05_Step3_PCA_MMD_visiualization.py
python figures_code/05_Step3_PCA_PC50_visiualization.py
python figures_code/05_Step3_PCA_R1R3_visiualization.py
python X05_Step5_PCA_R3_group_cov.py
```

### Stage 3 — Cross-Model Similarity (L2)

Cross-model / cross-dataset centered kernel alignment (CKA), aggregated into paradigm×domain block means.

```bash
python 08_Step3_CKA_cross_model_interlayer_analysis.py
python figures_code/06_Step1_CKA_dataset_feature_space_analysis_GPU.py
python figures_code/06_Step2_CKA_model_feature_space_analysis_GPU.py
python figures_code/06_Step3_CKA_mean_across_datasets_for_each_model.py
```

### Stage 4 — Frozen-Feature Downstream Validation (L3)

Clustering, $k$-NN classification, linear probing, object-level distance ratio, and image retrieval — all with **frozen features** (no task-head parameters).

```bash
python 07_Step1_K-means_clustering_analysis.py
python 07_Step2_01_K-NN_non_parametric_feature_discriminability.py
python 07_Step2_02_Linear_detection_fine-tuning_verification.py
python 07_Step3_01_object_feature_separability_calculation.py
python 07_Step3_02_object_K-NN_classification.py
python 07_Step4_01_object_feature_extraction_by_VFM_merge.py
python 07_Step4_02_image_retrieval_evaluation.py
```

### Stage 5 — Layer-wise Evolution (L4)

Normalized-depth trajectories of `R3`, $k$-NN, and NMI; attention-pattern analysis.

```bash
python figures_code/08_Step1_layer_depth_effect_analysis.py
python figures_code/08_Step2_attention_pattern_analysis.py
```

### Stage 6 — Statistical Verification

Spearman rank correlations with Benjamini–Hochberg correction, family-block bootstrap / permutation, Cohen's $d$ effect sizes, mixed-effects models, mutual-information decomposition (MINE), Wilcoxon signed-rank tests, mediation analysis, and external validity against partial fine-tuning accuracy.

```bash
python 09_Step0_general_data_preparation.py
python 09_Step2_0_Mixed_Effects_Model_Reanalysis.py
python 09_Step2_2_Analysis_of_feature_quality_intermediary.py
python 09_Step3_02_mutual_information.py
python 09_Step5_UAV_domain_gap_quantification.py
python 10_Combined_Fixes_Frechet_MLRSNet_Retrieval.py
python 10_Step0a_domain_taxonomy_audit.py
python 10_Step0b_contamination_audit.py
python 10_Step1c_hvar_dimension_control.py
python 10_Step2_mine_estimator.py
python 10_Step2d_projection_retention_redesign.py
python 10_Step4b_mixed_effects_formal.py
python 10_Step4c_cluster_permutation.py
python 10_Step5_external_validity_finetune.py
```

Supplementary statistics scripts live in `figures_code/`:

```bash
python figures_code/09_Step1_spearman_rank_correlation_analysis.py
python figures_code/09_Step2_1_cohens_d_effect_size.py
python figures_code/09_Step3_01_mutual_information.py
python figures_code/09_Step4_wilcoxon_signed_rank_test.py
python figures_code/10_Step1_sep_spectral_analysis.py
python figures_code/10_Step1b_sep_k_sensitivity.py
python figures_code/10_Step2b_mine_ablation.py
python figures_code/10_Step3_dual_mediation_analysis.py
python figures_code/10_Step4_cross_tool_validation.py
```

### Stage 7 — Paper Figures & Tables

```bash
python figures_code/11_fig3_Double_index_scatter_plot_of_MMD2_and_R3.py
python figures_code/11_fig4_Cross_model_CKA_Matrix_Block_Mean.py
python figures_code/11_fig5_Cluster_NMI_and_ARI_grouped_by_paradigm_and_domain_picture.py
python figures_code/11_fig5_Fisher_discriminant_ratio_picture.py
python figures_code/11_fig5_K_NN_Top1_classification_picture.py
python figures_code/11_fig5_K_NN_group_mapping_classification_picture.py
python figures_code/11_fig7_Panoramic_View_of_Object_Retrieval_Degradation_picture.py
python figures_code/11_fig8_Cross_Metric_Contrasts_picture.py
python "figures_code/11_fig8_Layer_by_layer_k_NN _evolution_curve_picture.py"
python figures_code/11_tab6_Paradigm_Domain_Grouping_PCA_Indicator_Mean.py
python 11_fig14_causal_mediation_analysis.py
python 11_tab12_Cluster_NMI_and_ARI_grouped_by_paradigm_and_domain.py
python figures_code/fig09_layer_wise_evolution.py
python figures_code/fig10_hvar_external_validity.py
python figures_code/fig11_paradigm_contrast_effect_sizes.py
python figures_code/fig16_per_dataset_domain_effect.py
```

## Exploratory Analyses

Cross-cutting complements to the four modules, kept out of the primary evaluation:

- **Spectral energy profile (SEP):** a 1D Fourier transform along the feature-coordinate axis, summarized by low-frequency concentration `LC` and spectrum entropy `Hspec` (`figures_code/04_Step1_Frequency_spectrum_analysis.py`). Descriptive only: the profile depends on the native feature-coordinate system and is not a measure of image-frequency content.
- **PCA projection-retention analysis:** variance retention after projecting features onto a low-dimensional principal subspace, with a Gaussian projection-retention proxy and noise-injected MINE estimation (`10_Step2d_projection_retention_redesign.py`).
- **External validity:** frozen-feature geometry versus partially fine-tuned Top-1 accuracy on AID and NWPU-RESISC45 (`10_Step5_external_validity_finetune.py`); `Hvar` is negatively associated with fine-tuned accuracy (pooled Spearman ρ = −0.74), reported descriptively on 8 backbones and 2 benchmarks.

## Customizing Models & Datasets

All evaluated models, paradigms, domains, and datasets are declared centrally in `utils/config.py`:

- `Config.VFM_MODELS` — backbone registry (name → model id, feature layers `out_indices`, `paradigm`, `domain`, `attention_pattern`).
- `Config.GROUP_MAPPING` — model → paradigm×domain group label (e.g. `SS-Disc(N)`, `MIM(RS)`, `Sup(RS-MTP)`, `MIM(RS-GFM)`, `Sup(Aer)`).
- `Config.CLS_IMAGE_NAMES` / `DET_CROP_IMAGE_NAMES` / `NATURAL_IMAGE_NAMES` — dataset lists.
- `Config.VLFM_MODELS` — optional vision-language foundation models for zero-shot evaluation (see `99_MLLM_Evaluation_*.py`, `P1_Step1_B_VLFM_evaluation_classification.py`).

To add a backbone, register it in `VFM_MODELS` and `GROUP_MAPPING`, then re-run Stage 1 feature extraction. Group labels are descriptive summaries of the evaluated collection, not controlled experimental groups.

## Citation

If you find this code useful in your research, please consider citing the paper:

```bibtex
@article{lu2026frozen,
  title   = {Frozen-feature evaluation of pre-trained vision backbones in remote sensing:
             Protocol dependence and associations between feature geometry and task performance},
  author  = {Lu, Wanjie and Niu, Chaoyang and Li, Yuanli and Liu, Wei and Zhu, Bao},
  journal = {ISPRS Journal of Photogrammetry and Remote Sensing},
  year    = {2026}
}
```

## Data availability

The source code, environment specification, evaluation scripts, model revisions, and a manifest of data splits and random seeds are available at
<https://github.com/LZS1991/MLLM-UAV-RS-Generalization-Evaluation.git>
(tag `v1.0-release`, which reproduces every table and figure of the article).

The complete per-model result tables in CSV form, the plotting data sources, and the full supporting-material archive are shared as a single archive, `supporting_materials.zip`, via Baidu Netdisk (百度网盘):
<https://pan.baidu.com/s/1JcOtfu_c8UGADhBdOgx6VQ?pwd=nmrm>
Extraction code (提取码): `nmrm`

All model weights are publicly available from Hugging Face and official repositories; all datasets are public benchmarks.

## License

The code is provided for research purposes. Third-party model code under `libraries/` and `models/` retains its own licenses.
