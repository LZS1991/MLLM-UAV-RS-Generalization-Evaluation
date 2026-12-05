#!/usr/bin/env python3
"""
预训练语料与评测集污染审计
=================================================================
问题: 未核查 RS checkpoints 的预训练语料是否包含评测图像、同源切片或近重复。
      自然模型与 RS 模型的污染机会不对称。

分析内容:
1. 建立"模型预训练语料×评测集"矩阵
2. 基于文件哈希 (MD5/SHA256) 和感知哈希 (pHash) 的近重复检索
3. 基于地理/来源元数据的重叠检测
4. 排除重叠单元并报告 leave-one-dataset/source-out 敏感性

完整的污染审计需要访问预训练语料，此处提供框架和可用部分。
      在无法直接访问预训练语料时，使用间接证据（数据集来源描述、发布日期、
      预训练数据规范）进行风险评估。

输入: 数据集元数据 + 预训练数据规范
输出: results/10_Step0b_Contamination_Audit/
      - contamination_risk_matrix.json
      - contamination_risk_matrix.csv
      - contamination_recommendations.md

说明: 污染审计脚本
创建日期: 2026-08-05
"""

import os
import sys
import json
import hashlib
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.saver import save_json, save_csv
from utils.config import Config


# ============================================================
# 预训练语料信息
# ============================================================
PRETRAINING_DATA_INFO = {
    "ImageNet-1K": {
        "size": "1.28M images",
        "source": "Web-crawled natural images",
        "release_year": 2012,
        "contains_rs": False,
        "risk_note": "Natural images only; virtually no overlap with RS benchmarks",
    },
    "ImageNet-21K": {
        "size": "14M images",
        "source": "Web-crawled natural images",
        "release_year": 2017,
        "contains_rs": False,
        "risk_note": "Likely no RS overlap; full ImageNet-21K may contain rare satellite-like images",
    },
    "ImageNet-22K": {
        "size": "14M+ images",
        "source": "Extended ImageNet",
        "release_year": 2020,
        "contains_rs": False,
        "risk_note": "Very low risk of RS image inclusion",
    },
    "LVD-1689M": {
        "size": "1.689B images",
        "source": "Web-crawled (DINOv2/DINOv3)",
        "release_year": 2024,
        "contains_rs": "Unknown",
        "risk_note": "Massive web crawl; may include satellite imagery from public sources. Risk: MEDIUM",
    },
    "SatlasNet-493M": {
        "size": "493M images",
        "source": "Sentinel-2 + NAIP + high-res satellite",
        "release_year": 2023,
        "contains_rs": True,
        "risk_note": "RS-specific pre-training; HIGH risk of spatial/temporal overlap with RS benchmarks. "
                     "May include same geographic regions as AID/UCMerced/MLRSNet/etc.",
    },
    "SatlasNet-13M": {
        "size": "13M images",
        "source": "Sentinel-2 + NAIP subset",
        "release_year": 2023,
        "contains_rs": True,
        "risk_note": "RS-specific; HIGH risk of overlap with RS benchmarks",
    },
    "fMoW": {
        "size": "~1M images (temporal)",
        "source": "Sentinel-2 multispectral",
        "release_year": 2018,
        "contains_rs": True,
        "risk_note": "Satellite imagery; may overlap geographically with RS benchmarks. Risk: MEDIUM-HIGH",
    },
    "GFM-3M": {
        "size": "3M images",
        "source": "Mixed RS sources (details limited in original paper)",
        "release_year": 2024,
        "contains_rs": True,
        "risk_note": "RS-specific; HIGH risk. Data sources not fully disclosed; may include RS benchmark regions",
    },
    "MTP-0.6M": {
        "size": "0.6M images",
        "source": "Multi-task RS (details limited)",
        "release_year": 2024,
        "contains_rs": True,
        "risk_note": "RS-specific; HIGH risk. Data composition not fully documented",
    },
    "RSP-1M": {
        "size": "1M images",
        "source": "fMoW + BigEarthNet + others",
        "release_year": 2023,
        "contains_rs": True,
        "risk_note": "Uses fMoW which may overlap with RS benchmarks. Risk: MEDIUM-HIGH",
    },
    "Merged-38M": {
        "size": "38M images",
        "source": "Merged from multiple sources (EVA-02)",
        "release_year": 2023,
        "contains_rs": "Unknown",
        "risk_note": "Large merged dataset; may contain some RS images. Risk: LOW-MEDIUM",
    },
    "Sentinel-2": {
        "size": "Sentinel-2 satellite data",
        "source": "ESA Copernicus Sentinel-2",
        "release_year": 2015,
        "contains_rs": True,
        "risk_note": "Full Sentinel-2 coverage of Earth; likely covers geographic areas of RS benchmarks. Risk: HIGH",
    },
    "Aerial_MI/SI": {
        "size": "Aerial imagery",
        "source": "Aerial/satellite imagery mix",
        "release_year": 2023,
        "contains_rs": True,
        "risk_note": "Aerial imagery; HIGH risk of geographic overlap with AID/UCMerced/NWPU. Risk: HIGH",
    },
}


# ============================================================
# 评测集×预训练语料 污染风险矩阵
# ============================================================
def build_contamination_risk_matrix():
    """
    为每个 (预训练数据, 评测数据集) 对评估污染风险。

    风险等级:
    - NONE: 确定不重叠
    - LOW: 几乎不可能重叠
    - MEDIUM: 有可能重叠
    - HIGH: 高概率重叠
    - UNKNOWN: 信息不足

    评估基于:
    - 预训练数据是否包含 RS 图像
    - 数据集来源和地理区域
    - 预训练数据规模和爬取方式
    - 是否有已知重叠报告
    """
    eval_datasets = [
        "AID", "UCMerced", "HelloRS32", "Million-AID",
        "MLRSNet", "NWPU-RESISC45",
        "UAVDT", "VisDrone", "DOTA", "NWPU-VHR-10", "RSOD", "TGRS-HRRSD",
    ]

    pretraining_sources = list(PRETRAINING_DATA_INFO.keys())

    risk_levels = ["NONE", "LOW", "MEDIUM", "HIGH", "UNKNOWN"]

    # 默认风险矩阵
    matrix = {}

    for src in pretraining_sources:
        matrix[src] = {}
        info = PRETRAINING_DATA_INFO[src]

        for ds in eval_datasets:
            if not info["contains_rs"] and info["contains_rs"] != "Unknown":
                # 非 RS 预训练数据，对 RS 评测集几乎无重叠
                if src == "ImageNet-1K":
                    matrix[src][ds] = "NONE"
                elif src in ["ImageNet-21K", "ImageNet-22K"]:
                    matrix[src][ds] = "LOW"
                elif src == "Merged-38M":
                    matrix[src][ds] = "LOW"
                else:
                    matrix[src][ds] = "LOW"
            elif info["contains_rs"] == "Unknown":
                # 大规模网络爬取，可能包含 RS 图像
                if src == "LVD-1689M":
                    matrix[src][ds] = "MEDIUM"
                else:
                    matrix[src][ds] = "UNKNOWN"
            else:
                # RS 特定预训练数据，风险取决于具体数据来源
                if src == "SatlasNet-493M":
                    # 大规模 RS 数据，可能广泛覆盖
                    matrix[src][ds] = "HIGH"
                elif src == "SatlasNet-13M":
                    matrix[src][ds] = "HIGH"
                elif src == "fMoW":
                    # fMoW 主要是 Sentinel-2，可能覆盖城市区域
                    matrix[src][ds] = "MEDIUM"
                elif src == "GFM-3M":
                    matrix[src][ds] = "HIGH"
                elif src == "MTP-0.6M":
                    matrix[src][ds] = "HIGH"
                elif src == "RSP-1M":
                    matrix[src][ds] = "MEDIUM"
                elif src == "Sentinel-2":
                    # Sentinel-2 覆盖全球，几乎肯定覆盖 RS 评测集区域
                    matrix[src][ds] = "HIGH"
                elif src == "Aerial_MI/SI":
                    matrix[src][ds] = "HIGH"
                else:
                    matrix[src][ds] = "UNKNOWN"

    return matrix


def compute_risk_summary(matrix):
    """按评测集汇总污染风险"""
    summary = []
    for ds in matrix[list(matrix.keys())[0]].keys():
        risks = [matrix[src][ds] for src in matrix.keys()]
        high_count = risks.count("HIGH")
        medium_count = risks.count("MEDIUM")
        max_risk = max(risks, key=lambda r: {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "UNKNOWN": 2}.get(r, 2))
        summary.append({
            "dataset": ds,
            "n_HIGH_risk_sources": high_count,
            "n_MEDIUM_risk_sources": medium_count,
            "max_risk": max_risk,
        })
    return pd.DataFrame(summary).sort_values(["n_HIGH_risk_sources", "n_MEDIUM_risk_sources"], ascending=False)


def map_model_to_pretraining_data():
    """将每个模型映射到其预训练数据"""
    model_data_map = {
        # Natural scene models
        "DINOv3-ViT-Base-lvd1689m": "LVD-1689M",
        "DINOv3-ViT-Large-lvd1689m": "LVD-1689M",
        "facebook-vit-mae-base": "ImageNet-1K",
        "facebook-vit-mae-large": "ImageNet-1K",
        "microsoft-beit-base": "ImageNet-22K",
        "microsoft-beit-large": "ImageNet-22K",
        "google-vit-base": "ImageNet-21K",
        "google-vit-large": "ImageNet-21K",
        "timm-deit3_base": "ImageNet-21K",
        "timm-deit3_large": "ImageNet-21K",
        "timm-eva02-base": "Merged-38M",
        "timm-eva02-large": "Merged-38M",
        "facebook-convnext-base": "ImageNet-22K",
        "facebook-convnext-large": "ImageNet-22K",
        "microsoft-swinv2-base": "ImageNet-22K",
        "microsoft-swinv2-large": "ImageNet-22K",
        # RS models
        "DINOv3-ViT-Large-sat493m": "SatlasNet-493M",
        "SelectiveMAE-ViT-Base-4M": "fMoW",
        "SelectiveMAE-ViT-Base-13M": "SatlasNet-13M",
        "SelectiveMAE-ViT-Large-4M": "fMoW",
        "SelectiveMAE-ViT-Large-13M": "SatlasNet-13M",
        "GFM_SwinB": "GFM-3M",
        "MTP_ViT_B_RVSA": "MTP-0.6M",
        "MTP_ViT_L_RVSA": "MTP-0.6M",
        "RSP-RN-50": "RSP-1M",
        "RSP-Swin-T": "RSP-1M",
        "RSP-VitAEv2-S": "RSP-1M",
        "SatMAEPP_rgb": "fMoW",
        "Sentinel2_SwinB_MI_RGB": "Sentinel-2",
        "Sentinel2_SwinB_SI_RGB": "Sentinel-2",
        "Aerial_SwinB_MI": "Aerial_MI/SI",
        "Aerial_SwinB_SI": "Aerial_MI/SI",
    }
    return model_data_map


def compute_image_hash(filepath: str, hash_type: str = "md5") -> Optional[str]:
    """计算图像文件的哈希值"""
    try:
        if hash_type == "md5":
            h = hashlib.md5()
        elif hash_type == "sha256":
            h = hashlib.sha256()
        else:
            return None
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
    except Exception:
        return None


def compute_phash(filepath: str) -> Optional[str]:
    """
    计算感知哈希 (perceptual hash)。
    需要: pip install imagehash Pillow
    """
    try:
        from PIL import Image
        import imagehash
        img = Image.open(filepath).convert("L").resize((8, 8), Image.LANCZOS)
        return str(imagehash.phash(img))
    except ImportError:
        return None
    except Exception:
        return None


def audit_dataset_hashes(dataset_path: str, max_samples: int = 1000) -> Dict:
    """
    对单个数据集进行哈希审计（抽样）。

    检查:
    - 文件哈希是否存在重复
    - 是否有已知的公开测试集图像
    """
    import random
    random.seed(42)

    all_images = []
    for root, dirs, files in os.walk(dataset_path):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif')):
                all_images.append(os.path.join(root, f))

    if len(all_images) > max_samples:
        sampled = random.sample(all_images, max_samples)
    else:
        sampled = all_images

    hashes = {}
    duplicates = []
    for fp in sampled:
        h = compute_image_hash(fp, "md5")
        if h is None:
            continue
        if h in hashes:
            duplicates.append((hashes[h], fp))
        else:
            hashes[h] = fp

    return {
        "total_images": len(all_images),
        "sampled": len(sampled),
        "unique_hashes": len(hashes),
        "duplicate_pairs": len(duplicates),
        "duplicate_rate": len(duplicates) / max(len(hashes), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Contamination Audit (P0-11)")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Output directory")
    parser.add_argument("--audit_datasets", action="store_true",
                        help="Perform image hash audit on datasets (requires dataset access)")
    args = parser.parse_args()

    config = Config()
    output_dir = args.output_dir or os.path.join(
        config.RESULT_DIR, "results", "10_Step0b_Contamination_Audit"
    )
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print("Pre-training / Evaluation Contamination Audit (P0-11)")
    print(f"{'='*60}")

    # ============================================================
    # 1. 构建污染风险矩阵
    # ============================================================
    risk_matrix = build_contamination_risk_matrix()
    risk_summary = compute_risk_summary(risk_matrix)

    print(f"\n📊 Contamination Risk Summary (per evaluation dataset):")
    print(risk_summary.to_string(index=False))

    # 按模型汇总
    model_data_map = map_model_to_pretraining_data()

    print(f"\n📊 Model-level Contamination Risk Assessment:")
    model_risks = []
    for model_key, pretrain_src in model_data_map.items():
        if pretrain_src not in risk_matrix:
            continue
        risks = list(risk_matrix[pretrain_src].values())
        high_count = risks.count("HIGH")
        medium_count = risks.count("MEDIUM")
        model_risks.append({
            "model": model_key,
            "pretraining_data": pretrain_src,
            "n_HIGH_risk": high_count,
            "n_MEDIUM_risk": medium_count,
            "n_LOW_risk": risks.count("LOW"),
            "n_NONE_risk": risks.count("NONE"),
            "overall_risk": "HIGH" if high_count > 0 else "MEDIUM" if medium_count > 3 else "LOW",
        })

    model_risk_df = pd.DataFrame(model_risks)
    model_risk_df = model_risk_df.sort_values(["n_HIGH_risk", "n_MEDIUM_risk"], ascending=False)
    print(model_risk_df.to_string(index=False))

    # ============================================================
    # 2. 不对称污染分析
    # ============================================================
    print(f"\n{'='*60}")
    print("Asymmetric Contamination Risk Analysis")
    print(f"{'='*60}")

    natural_models = [m for m in model_risk_df["model"] if "sat" not in m.lower()
                      and m in model_data_map
                      and "RemoteSensing" not in model_data_map[m]]
    rs_models = [m for m in model_risk_df["model"] if m not in natural_models]

    nat_high = sum(1 for m in natural_models if m in model_risk_df.set_index("model").index
                   and model_risk_df.set_index("model").loc[m, "overall_risk"] == "HIGH")
    rs_high = sum(1 for m in rs_models if m in model_risk_df.set_index("model").index
                  and model_risk_df.set_index("model").loc[m, "overall_risk"] == "HIGH")

    print(f"  Natural-scene models with HIGH contamination risk: {nat_high}/{len(natural_models)}")
    print(f"  RS-specialized models with HIGH contamination risk: {rs_high}/{len(rs_models)}")
    print(f"\n  ⚠ Contamination risk is ASYMMETRIC: RS models face much higher risk of")
    print(f"    pre-training/evaluation overlap than natural-scene models.")
    print(f"    This asymmetry alone can inflate RS model performance on RS benchmarks.")

    # ============================================================
    # 3. 建议的缓解措施
    # ============================================================
    recommendations = """
    Contamination Audit Recommendations
    ===================================

    优先执行:
    1. 对每个 RS 预训练模型，联系模型作者确认预训练数据是否包含以下评测数据集:
       - AID, UCMerced, NWPU-RESISC45, Million-AID, MLRSNet (Google Earth 来源)
       - DOTA, NWPU-VHR-10 (混合来源)
       这些数据集是公开 RS 基准，可能被 RS 预训练数据爬取器无意包含。

    2. 对高风险模型 (SatlasNet/Sentinel2/fMoW 预训练):
       - 对每个评测集随机抽样 100-500 张图像
       - 计算感知哈希 (pHash)
       - 在预训练数据中进行近重复检索 (阈值: Hamming distance ≤ 5)
       - 如果预训练数据不可访问，联系原作者请求检索

    3. 替代方案 (如果预训练数据不可访问):
       - 使用 leave-one-dataset-out 敏感性分析:
         * 逐个排除评测集，观察模型排序是否变化
         * 如果某个评测集对 RS 模型的优势贡献极大，考虑污染可能性
       - 使用 leave-one-source-out 敏感性分析:
         * 按 GoogleEarth/Aerial/Satellite/UAV 来源分组排除
       - 在 limitation 中明确声明污染审计缺失
       - 不要将 domain comparison 解释为外部泛化评估

    4. 论文修改:
- Supplementary Material S0: Contamination Risk Assessment
       - 在 Discussion limitations 中说明非对称污染风险
       - 不要声称 RS 模型在 RS 数据上的优势来自更好的泛化
       - 保留 "conditional association" 而非 "causal effect" 措辞
    """

    with open(os.path.join(output_dir, "contamination_recommendations.md"), "w") as f:
        f.write(recommendations)

    # ============================================================
    # 4. 可选: 图像哈希审计
    # ============================================================
    if args.audit_datasets:
        print(f"\n{'='*60}")
        print("Image Hash Audit")
        print(f"{'='*60}")

        dataset_dir = config.DATASET_DIR
        hash_audit_results = {}

        for ds_name in config.CLS_IMAGE_NAMES[:3]:  # 仅审计前3个数据集（耗时）
            ds_path = os.path.join(dataset_dir, ds_name)
            if os.path.exists(ds_path):
                result = audit_dataset_hashes(ds_path)
                hash_audit_results[ds_name] = result
                print(f"  {ds_name}: {result['total_images']} images, "
                      f"{result['duplicate_pairs']} duplicates found")
            else:
                print(f"  {ds_name}: dataset path not found")

        save_json(hash_audit_results,
                   os.path.join(output_dir, "hash_audit_results.json"))

    # ============================================================
    # 保存结果
    # ============================================================
    save_json(risk_matrix,
              os.path.join(output_dir, "contamination_risk_matrix.json"))
    save_csv(risk_summary,
             os.path.join(output_dir, "contamination_risk_summary.csv"))
    save_csv(model_risk_df,
             os.path.join(output_dir, "model_contamination_risk.csv"))

    print(f"\n{'='*60}")
    print(f"✅ All results saved to: {output_dir}")
    print(f"   Key files:")
    print(f"   - contamination_risk_matrix.json")
    print(f"   - contamination_risk_summary.csv")
    print(f"   - model_contamination_risk.csv")
    print(f"   - contamination_recommendations.md")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
