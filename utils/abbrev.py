# config.py
# 数据集、模型分组和模型缩写配置文件
# 严格按照"全称为键，缩写为值"的原则设计

# ===================== 1. 数据集配置 =====================
# 格式: {全称: 缩写}
DATASET_CONFIG = {
    # 场景分类数据集
    "AID": "AID",
    "UC Merced Land-Use": "UCMerced",
    "UCMerced_LandUse": "UCMerced",
    "HelloRS32": "HelloRS32",
    "Million-AID": "Million-AID",
    "Million_AID": "Million-AID",
    "MLRSNet": "MLRSNet",
    "MLRSNetDataset": "MLRSNet",
    "NWPU-RESISC45": "NWPU",

    # 目标检测数据集
    "NWPU-VHR-10": "NWPU-VHR",
    "RSOD": "RSOD",
    "TGRS-HRRSD": "HRRSD",
    "DOTA-v2.0": "DOTA-v2.0",
    "VisDrone2019-DET": "VisDrone",
    "UAVDT": "UAVDT",

    # 基线数据集
    "ImageNet-1K": "ImageNet-1K"
}

# ===================== 2. 模型分组配置 =====================
# 格式: {全称: 缩写}
MODEL_GROUP_CONFIG = {
    "SS-Disc + Natural": "SS-Disc(N)",
    "SS-Disc + RS": "SS-Disc(RS)",
    "MIM + Natural": "MIM(N)",
    "MIM + RS": "MIM(RS)",
    "MIM + RS (GFM)": "MIM(RS-GFM)",
    "Supervised + Natural": "Sup(N)",
    "Supervised + RS": "Sup(RS)",
    "Supervised + RS (MTP)": "Sup(RS-MTP)",
    "Supervised + Aerial": "Sup(Aer)"
}

# ===================== 3. 模型缩写配置 =====================
# 格式: {全称: 缩写}
MODEL_ABBREV_CONFIG = {
    # 无人机/航空影像模型
    "Aerial_SwinB_MI": "Aerial-SwinB-MI",
    "Aerial_SwinB_SI": "Aerial-SwinB-SI",

    # DINOv3 系列
    "DINOv3-ViT-Base-lvd1689m": "DINOv3-ViT-B",
    "DINOv3-ViT-Large-lvd1689m": "DINOv3-ViT-L",
    "DINOv3-ViT-Large-sat493m": "DINOv3-ViT-L-sat",

    # GFM/MTP 模型
    "GFM_SwinB": "GFM",
    "MTP_ViT_B_RVSA": "MTP-ViT-B",
    "MTP_ViT_L_RVSA": "MTP-ViT-L",

    # RSP 系列
    "RSP-RN-50": "RSP-RN-50",
    "RSP-Swin-T": "RSP-Swin-T",
    "RSP-VitAEv2-S": "RSP-VitAEv2-S",

    # SelectiveMAE 系列
    "SelectiveMAE-ViT-Base-13M": "SelectiveMAE-ViT-B-13M",
    "SelectiveMAE-ViT-Base-4M": "SelectiveMAE-ViT-B-4M",
    "SelectiveMAE-ViT-Large-13M": "SelectiveMAE-ViT-L-13M",
    "SelectiveMAE-ViT-Large-4M": "SelectiveMAE-ViT-L-4M",

    # 其他模型
    "SatMAEPP_rgb": "SatMAE++",
    "facebook-convnext-base": "ConvNeXt-B",
    "facebook-convnext-large": "ConvNeXt-L",
    "google-vit-base": "ViT-B",
    "google-vit-large": "ViT-L",
    "Sentinel2_SwinB_MI_RGB": "SwinB-MI",
    "Sentinel2_SwinB_SI_RGB": "SwinB-SI",
    "Aerial_SwinB_SI": "SwinB-Aer",
    "MTP_ViT_B_RVSA": "SwinB-MTP",
    "DINOv3-ViT-Large-sat493m": "DINOv3-ViT-L-RS"
}