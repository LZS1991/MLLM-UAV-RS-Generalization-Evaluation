# ============================================================
# Configuration
# ============================================================
import os
from typing import List

# Repository root. This file lives at <repo>/utils/config.py.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve_path(var_name: str, default_rel: str) -> str:
    """Resolve a directory from an environment variable, else from a repo-relative default.

    The trailing separator is preserved so that downstream string concatenation
    such as ``Config.RESULT_DIR + 'cache/x.npy'`` keeps working unchanged.
    """
    raw = os.environ.get(var_name) or os.path.join(REPO_ROOT, default_rel)
    path = os.path.abspath(os.path.expanduser(raw))
    return path if path.endswith(os.sep) else path + os.sep


class Config:
    epochs: int = 50
    batch_size: int = 128  # 线性探测分类器训练时的 batch size
    feature_batch_size: int = 64  # 【新增】特征提取时的 batch size，避免 OOM
    learning_rates: List[float] = [1e-3, 5e-3, 1e-2, 5e-2, 1e-1]
    weight_decay: float = 1e-4
    val_split: float = 0.2
    test_split: float = 0.2
    random_seed: int = 42
    data_root: str = './data'
    dataset_name: str = 'AID'

    K_NN: int = 5

    # Path configuration. Every entry is resolved from an environment variable first and
    # falls back to a directory inside the repository, so no machine-specific absolute
    # path is hard-coded and the code runs anywhere after cloning.
    #   MLLM_DATA_ROOT      dataset root (scene classification images and detection crops)
    #   MLLM_DET_DATA_ROOT  root of the detection crop cache
    #   MLLM_MODEL_CACHE    Hugging Face / torch.hub download cache
    #   MLLM_WEIGHTS_DIR    local pre-trained checkpoint directory
    #   MLLM_RESULT_DIR     root of all caches, tables and figures written by the pipeline
    DATASET_DIR = _resolve_path("MLLM_DATA_ROOT", "data")
    DET_DATASET_DIR = _resolve_path("MLLM_DET_DATA_ROOT", "data")
    CUSTOM_CACHE_DIR = _resolve_path("MLLM_MODEL_CACHE", "model_cache")
    TORCH_WEIGHTS_PATH = _resolve_path("MLLM_WEIGHTS_DIR", os.path.join("model_cache", "checkpoints"))
    RESULT_DIR = _resolve_path("MLLM_RESULT_DIR", "results")
    PAPER_DATA_DIR = _resolve_path("MLLM_PAPER_DATA", "paper_data")
    MANUSCRIPT_DIR = _resolve_path("MLLM_MANUSCRIPT", "manuscript")

    CLS_IMAGE_NAMES = [
        "AID",
        "UCMerced_LandUse",
        "HelloRS32",
        "Million_AID",
        "MLRSNetDataset",
        "NWPU-RESISC45"
    ]

    DET_CROP_IMAGE_NAMES = [
        "UAVDT_COCO_cropped_objects_224",
        "VisDrone2019-DET-COCO_cropped_objects_224",
        "DOTA-v2.0_cropped_objects_224",
        "NWPU_VHR-10_cropped_objects_224",
        "RSOD_cropped_objects_224",
        "TGRS-HRRSD_cropped_objects_224",
    ]

    NATURAL_IMAGE_NAMES = [
        "ImageNet1K_val",
    ]

    NUM_PERTURBATIONS_PER_TYPE = 5  # 每种扰动类型的扰动图像数量
    PERTURBED_IMAGES_DIR = "./results_stability/perturbed_images"

    IMAGE_SIZE = 224
    IMAGE_MEAN = (0.485, 0.456, 0.406)
    IMAGE_STD = (0.229, 0.224, 0.225)
    PATCH_SIZE = 16
    NUM_FEATURES = 512  # 模型输出特征维度

    # ---------- VFM ----------
    vfm_feature_cache_dir_det: str = os.path.join(RESULT_DIR, 'cache/00_Step1_VFM_detection_extraction_features')
    vfm_feature_cache_dir_det_ms: str = os.path.join(RESULT_DIR, 'cache/00_Step1_VFM_detection_extraction_features_ms')
    vfm_feature_cache_dir_cls: str = os.path.join(RESULT_DIR, 'cache/00_Step1_VFM_classification_extraction_features')
    vfm_feature_cache_dir_cls_ms: str = os.path.join(RESULT_DIR, 'cache/00_Step1_VFM_classification_extraction_features_ms')
    vfm_attention_cache_dir_cls: str = os.path.join(RESULT_DIR, 'cache/00_Step1_VFM_classification_extraction_attention')
    vfm_feature_cache_dir: str = os.path.join(RESULT_DIR, 'cache/P1_Step1_B_VFM_evaluation_classification')
    det_feature_cache_dir: str = os.path.join(RESULT_DIR, 'cache/07_Step1_VFM_detection_extraction_features')

    # ---------- VLFM ----------
    vlfm_output_dir = os.path.join(RESULT_DIR, 'results/P1_Step1_B_VLFM_zero_shot')
# 特征缓存目录（对齐 VFM 脚本的缓存路径风格）
    vlfm_feature_cache_dir = os.path.join(RESULT_DIR, 'cache/P1_Step1_B_VLFM_evaluation_classification')

    # ---------- 零样本 Prompt ----------
    CLIP_PROMPT_TEMPLATE = "a remote sensing image of {class}"  # 对齐 Git-RSCLIP 官方 prompt 风格
    MLLM_PROMPT_TEMPLATE = (
        "This is a remote sensing image. Please select the main scene type in this image from options: {class_list}."
        "Please select with only one word, and it must be exactly one of the options, no other words are allowed."
    )

    # ---------- 待测视觉语言模型 ----------
    VLFM_MODELS = {
        # "Git-RSCLIP": {
        #     "model_name": "lcybuaa/Git-RSCLIP",
        #     "type": "clip"
        # },
        # "Git-RSCLIP-base": {
        #     "model_name": "lcybuaa/Git-RSCLIP-base",
        #     "type": "clip"
        # },
        # "RemoteCLIP-ViT-B-32": {
        #     "model_name": "remote_clip/RemoteCLIP-ViT-B-32.pt",
        #     "type": "clip"
        # },
        # "RemoteCLIP-ViT-L-14": {
        #     "model_name": "remote_clip/RemoteCLIP-ViT-L-14.pt",
        #     "type": "clip"
        # },
        # "RemoteSensing-Qwen2.5-VL-3B-Instruct": {
        #     "model_name": "AdaptLLM/remote-sensing-Qwen2.5-VL-3B-Instruct",
        #     "use_global_features": True,
        #     "type": "mllm"
        # },
        # "Qwen3-VL-2B-Instruct": {
        #     "model_name": "Qwen/Qwen3-VL-2B-Instruct",
        #     "use_global_features": True,
        #     "type": "mllm"
        # },
        # "Qwen3.5-0.8B": {
        #     "model_name": "Qwen/Qwen3.5-0.8B",
        #     "use_global_features": True,
        #     "type": "mllm"
        # },
        # "google-siglip2-base": {
        #     "model_name": "google/siglip2-base-patch16-224",
        #     "use_global_features": True,
        #     "out_indices": [2, 5, 8, 11]
        # },
        # "SmolVLM-256-Instruct": {
        #     "model_name": "HuggingFaceTB/SmolVLM-256M-Instruct",
        #     "use_global_features": True,
        #     "type": "mllm"
        # },
        # "SmolVLM-500M-Instruct": {
        #     "model_name": "HuggingFaceTB/SmolVLM-500M-Instruct",
        #     "use_global_features": True,
        #     "type": "mllm"
        # },
    }

    # 所有待测模型
    VFM_MODELS = {
        "DINOv3-ViT-Base-lvd1689m": {
            "model_name": "facebook/dinov3-vitb16-pretrain-lvd1689m",
            "use_global_features": True,
            "out_indices": [3, 6, 9, 12],
            "paradigm": "SS-Discriminative",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "DINOv3-ViT-Large-lvd1689m": {
            "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
            "use_global_features": True,
            "out_indices": [6, 12, 18, 24],
            "paradigm": "SS-Discriminative",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "DINOv3-ViT-Large-sat493m": {
            "model_name": "facebook/dinov3-vitl16-pretrain-sat493m",
            "use_global_features": True,
            "out_indices": [6, 12, 18, 24],
            "paradigm": "SS-Discriminative",
            "domain": "RemoteSensingSat",
            "attention_pattern": "cls"
        },
        "SelectiveMAE-ViT-Base-4M": {
            "model_name": "initiacms/SelectiveMAE/vit-base-opticalrs4m.pth",
            "use_global_features": True,
            "out_indices": [2, 5, 8, 11],
            "paradigm": "MIM",
            "domain": "RemoteSensingSat",
            "attention_pattern": "cls"
        },
        "SelectiveMAE-ViT-Base-13M": {
            "model_name": "initiacms/SelectiveMAE/vit-base-opticalrs13m.pth",
            "use_global_features": True,
            "out_indices": [2, 5, 8, 11],
            "paradigm": "MIM",
            "domain": "RemoteSensingSat",
            "attention_pattern": "cls"
        },
        "SelectiveMAE-ViT-Large-4M": {
            "model_name": "initiacms/SelectiveMAE/vit-large-opticalrs4m.pth",
            "use_global_features": True,
            "out_indices": [2, 5, 8, 11],
            "paradigm": "MIM",
            "domain": "RemoteSensingSat",
            "attention_pattern": "cls"
        },
        "SelectiveMAE-ViT-Large-13M": {
            "model_name": "initiacms/SelectiveMAE/vit-large-opticalrs13m.pth",
            "use_global_features": True,
            "out_indices": [2, 5, 8, 11],
            "paradigm": "MIM",
            "domain": "RemoteSensingSat",
            "attention_pattern": "cls"
        },
        "RSP-RN-50": {
            "model_name": "rsp/rsp-resnet-50-ckpt.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "SS-Discriminative",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "RSP-Swin-T": {
            "model_name": "rsp/rsp-swin-t-ckpt.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "SS-Discriminative",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "RSP-VitAEv2-S": {
            "model_name": "rsp/rsp-vitaev2-s-ckpt.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "SS-Discriminative",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "google-vit-base": {
            "model_name": "google/google-vit-base-patch16-224-in21k",
            "use_global_features": True,
            "out_indices": [3, 6, 9, 12],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "google-vit-large": {
            "model_name": "google/google-vit-large-patch16-224-in21k",
            "use_global_features": True,
            "out_indices": [6, 12, 18, 24],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "facebook-convnext-base": {
            "model_name": "facebook/convnextv2-base-22k-224",
            "use_global_features": True,
            "out_indices": [1, 2, 3, 4],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "none"
        },
        "facebook-convnext-large": {
            "model_name": "facebook/convnextv2-large-22k-224",
            "use_global_features": True,
            "out_indices": [1, 2, 3, 4],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "none"
        },
        "microsoft-beit-base": {
            "model_name": "microsoft/beit-base-patch16-224",
            "use_global_features": True,
            "out_indices": [3, 6, 9, 12],
            "paradigm": "MIM",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "microsoft-beit-large": {
            "model_name": "microsoft/beit-large-patch16-224",
            "use_global_features": True,
            "out_indices": [6, 12, 18, 24],
            "paradigm": "MIM",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "microsoft-swinv2-base": {
            "model_name": "microsoft/swinv2-base-patch4-window16-256",
            "use_global_features": True,
            "out_indices": [1, 2, 3, 4],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "none"
        },
        "microsoft-swinv2-large": {
            "model_name": "microsoft/swinv2-large-patch4-window12-192-22k",
            "use_global_features": True,
            "out_indices": [1, 2, 3, 4],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "none"
        },
        "timm-eva02-base": {
            "model_name": "eva02_base_patch14_224.mim_in22k",
            "use_global_features": True,
            "out_indices": [2, 5, 8, 11],
            "paradigm": "MIM",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "timm-eva02-large": {
            "model_name": "eva02_large_patch14_224.mim_in22k",
            "use_global_features": True,
            "out_indices": [5, 11, 17, 23],
            "paradigm": "MIM",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "timm-deit3_base": {
            "model_name": "deit3_base_patch16_224.fb_in1k",
            "use_global_features": True,
            "out_indices": [2, 5, 8, 11],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "timm-deit3_large": {
            "model_name": "deit3_large_patch16_224.fb_in22k_ft_in1k",
            "use_global_features": True,
            "out_indices": [5, 11, 17, 23],
            "paradigm": "Supervised",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "Sentinel2_SwinB_MI_RGB": {
            "model_name": "satlas/sentinel2_swinb_mi_rgb.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "Supervised",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "Sentinel2_SwinB_SI_RGB": {
            "model_name": "satlas/sentinel2_swinb_si_rgb.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "Supervised",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "Aerial_SwinB_SI": {
            "model_name": "satlas/aerial_swinb_si.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "Supervised",
            "domain": "RemoteSensingAerial",
            "attention_pattern": "none"
        },
        "Aerial_SwinB_MI": {
            "model_name": "satlas/aerial_swinb_mi.pth",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "Supervised",
            "domain": "RemoteSensingAerial",
            "attention_pattern": "none"
        },
        # ★ 2026-11-10 核查：gfm_swinb.pth 是 Swin-Base（embed_dim=128、
        #   depths=[2,2,18,2]、window=6、img_size=192），原构建按 Swin-Tiny
        #   (96/[2,2,6,2]/window7) 且 ckpt 带 encoder. 前缀，strict=False 下
        #   实际赋值 0 个参数。arch 字段供加载器选择正确构建路径。
        "GFM_SwinB": {
            "model_name": "GFM/gfm_swinb.pth",
            "arch": "swin_base_gfm",
            "use_global_features": True,
            "out_indices": [0, 1, 2, 3],
            "paradigm": "MIM",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "MTP_ViT_B_RVSA": {
            "model_name": "MTP/last_vit_b_rvsa_ss_is_rd_pretrn_model_encoder.pth",
            "use_global_features": True,
            "out_indices": [3, 5, 7, 11],
            "paradigm": "Supervised",
            "domain": "RemoteSensing",
            "attention_pattern": "none"
        },
        "MTP_ViT_L_RVSA": {
            "model_name": "MTP/last_vit_l_rvsa_ss_is_rd_pretrn_model_encoder.pth",
            "use_global_features": True,
            "out_indices": [7, 11, 15, 23],
            "paradigm": "Supervised",
            "domain": "RemoteSensing",
            "attention_pattern": "none"
        },
        "SatMAEPP_rgb": {
            "model_name": "SatMAEPP/checkpoint_ViT-L_pretrain_fmow_rgb.pth",
            "use_global_features": True,
            "out_indices": [5, 11, 17, 23],
            "paradigm": "MIM",
            "domain": "RemoteSensingSat",
            "attention_pattern": "none"
        },
        "facebook-vit-mae-base": {
            "model_name": "facebook/vit-mae-base",
            "use_global_features": True,
            "out_indices": [3, 6, 9, 12],
            "paradigm": "MIM",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
        "facebook-vit-mae-large": {
            "model_name": "facebook/vit-mae-large",
            "use_global_features": True,
            "out_indices": [6, 12, 18, 24],
            "paradigm": "MIM",
            "domain": "NaturalScene",
            "attention_pattern": "cls"
        },
    }

    GROUP_MAPPING = {
        # SS-Discriminative + NaturalScene
        'DINOv3-ViT-Base-lvd1689m': 'SS-Disc(N)',
        'DINOv3-ViT-Large-lvd1689m': 'SS-Disc(N)',
        # SS-Discriminative + RemoteSensing
        'DINOv3-ViT-Large-sat493m': 'SS-Disc(RS)',
        'RSP-RN-50': 'SS-Disc(RS)',
        'RSP-Swin-T': 'SS-Disc(RS)',
        'RSP-VitAEv2-S': 'SS-Disc(RS)',
        # MIM + NaturalScene
        'microsoft-beit-base': 'MIM(N)',
        'microsoft-beit-large': 'MIM(N)',
        'timm-eva02-base': 'MIM(N)',
        'timm-eva02-large': 'MIM(N)',
        'facebook-vit-mae-base': 'MIM(N)',
        'facebook-vit-mae-large': 'MIM(N)',
        # MIM + RemoteSensing
        'SelectiveMAE-ViT-Base-4M': 'MIM(RS)',
        'SelectiveMAE-ViT-Base-13M': 'MIM(RS)',
        'SelectiveMAE-ViT-Large-4M': 'MIM(RS)',
        'SelectiveMAE-ViT-Large-13M': 'MIM(RS)',
        'SatMAEPP_rgb': 'MIM(RS)',
        # Supervised + NaturalScene
        'google-vit-base': 'Sup(N)',
        'google-vit-large': 'Sup(N)',
        'facebook-convnext-base': 'Sup(N)',
        'facebook-convnext-large': 'Sup(N)',
        'microsoft-swinv2-base': 'Sup(N)',
        'microsoft-swinv2-large': 'Sup(N)',
        'timm-deit3_base': 'Sup(N)',
        'timm-deit3_large': 'Sup(N)',
        # Supervised Remote Sensing
        'Sentinel2_SwinB_SI_RGB': 'Sup(RS)',
        'Sentinel2_SwinB_MI_RGB': 'Sup(RS)',
        'Aerial_SwinB_SI': 'Sup(Aer)',
        'Aerial_SwinB_MI': 'Sup(Aer)',
        # Special GFM/MTP clusters
        'GFM_SwinB': 'MIM(RS-GFM)',
        'MTP_ViT_B_RVSA': 'Sup(RS-MTP)',
        'MTP_ViT_L_RVSA': 'Sup(RS-MTP)',
    }

    # -------------------------- 配色配置（核心优化：高对比度） --------------------------
    # 两两配对专用高对比度配色（优先使用）
    PAIR_COLORS = ['#1f77b4', '#ff7f0e']  # 深蓝 + 亮橙（视觉区分度极高）
    # 多数据集扩展配色（补充高对比度色）
    EXTENDED_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']
    # 生成图片的DPI
    DPI = 1200


# ============================================================
# 统一期刊级调色板（转发入口）
# 用法：from utils.config import Config, GROUP_COLORS, get_cmap, ...
# ============================================================
from utils.palette import (  # noqa: E402
    PRIMARY, GROUP_COLORS, GROUP_ORDER, PARADIGM_COLORS, DOMAIN_COLORS, PALETTE,
    get_colors, get_cmap, group_color, group_colors, journal_style, set_seaborn,
)
