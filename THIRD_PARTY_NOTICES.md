# Third-Party Notices

This repository vendors a trimmed subset of four upstream code bases under
`libraries/`. Only the modules required for frozen-feature extraction and model
construction are kept; training loops, data tooling and demo assets were removed.
The upstream copyright headers are preserved verbatim in the individual files.

If you redistribute this repository or a derivative, the upstream licence of each
component governs that component, not the licence of this repository.

## libraries/RSP

Files: `rsp_model.py`, `swin_transformer.py`, `resnet.py`, and the related
blocks they import.

Origin: the Swin Transformer implementation from Microsoft Research, adapted for
remote-sensing pre-training. The file headers state `Copyright (c) 2021 Microsoft`
and `Licensed under The MIT License`.

Upstream: https://github.com/microsoft/Swin-Transformer

Action required before release: confirm which RSP pre-trained checkpoint the
paper reports and cite its release page in the model table.

## libraries/MTP

Files: `vit_rvsa_mtp.py`, `vit_rvsa_dino.py`, and the DCNv3 operator sources under
`ops_dcnv3/` (CPU, CUDA and HIP kernels, plus the PyTorch function bindings).

Origin: a plain-ViT backbone with the Re-parameterized Vision-Specific Attention
(RVSA) used by remote-sensing foundation models, together with the DCNv3
deformable operator.

Licence status: the transferred files carry no copyright or licence header. The
build artefacts that did carry path metadata were deleted, not the source.

Action required before release: confirm the licence of the RVSA and DCNv3
upstream releases and add the corresponding header or notice. Until that is done,
this component should be described in the README as research code provided
as-is, and the release should not claim MIT or Apache-2.0 coverage for it.

## libraries/SelectiveMAE

Files: `models_vit.py` and the supporting modules.

Origin: Meta's Masked Autoencoder (MAE) ViT implementation with the selective
token strategy. The header states `Copyright (c) Meta Platforms, Inc. and
affiliates` and `This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree`, i.e. the MIT licence of
the MAE release.

Upstream: https://github.com/facebookresearch/mae

## libraries/satmae_pp.py

Origin: SatMAE++ built on MAE, with components from timm and DeiT. The header
credits MAE, timm and DeiT.

Upstream licences: MAE is MIT, timm is Apache-2.0, DeiT is Apache-2.0.

## Model weights

No pre-trained weights are distributed with this repository. Every checkpoint is
downloaded at first use from Hugging Face or from the original release page, and
each carries its own licence. See `docs/DATA_PREPARATION.md` section 4 for the
list of checkpoints the code expects to find under `MLLM_WEIGHTS_DIR`.

## Datasets

All evaluation datasets are third-party public benchmarks listed in
`docs/DATA_PREPARATION.md` section 2. They are not redistributed here. Users must
obtain each dataset from its own provider and comply with that provider's terms.
