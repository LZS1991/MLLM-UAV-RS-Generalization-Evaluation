#!/usr/bin/env python3
"""
视觉语言模型零样本场景分类评估（仅 VLM）：适配 Git-RSCLIP 官方调用版
=============================================
实现要点:
- 完全对齐 Git-RSCLIP 官方调用方式（processor 同时处理文本+图像，使用 logits_per_image）
- 保留 RemoteCLIP 原有逻辑
- 所有 CLIP‑like 模型图像预处理仍使用统一的 224×224 标准化
- 保存图像特征与文本特征到本地缓存
"""

import os
import json
import argparse
import warnings
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor

from models.huggingface_model import init_smolvlm_model, git_rsclip_zero_shot_classify, smolvlm_zero_shot_classify
from models.open_clip_model import init_remoteclip_model, remoteclip_zero_shot_classify
from models.qwen_model import init_qwen25vl_model, init_qwen3vl_model, init_qwen35_model, qwenvl_zero_shot_classify
from utils.config import Config

# 适配 modelscope 下载（如果需要）
try:
    from modelscope import snapshot_download
except ImportError:
    print("警告：未安装 modelscope，若使用 Git-RSCLIP 需先安装：pip install modelscope")

warnings.filterwarnings('ignore')

config = Config()


# ============================================================
# 工具函数
# ============================================================
def load_image_paths_and_labels(dataset_path, num_images_per_class=None):
    """从目录加载图像路径和标签"""
    class_names = sorted([d for d in os.listdir(dataset_path)
                          if os.path.isdir(os.path.join(dataset_path, d))])
    image_paths, labels = [], []
    for idx, cls in enumerate(class_names):
        cls_dir = os.path.join(dataset_path, cls)
        imgs = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif'))]
        if num_images_per_class:
            imgs = imgs[:num_images_per_class]
        image_paths.extend(imgs)
        labels.extend([idx] * len(imgs))
    return image_paths, np.array(labels), class_names


# ============================================================
# 模型加载与零样本推理
# ============================================================
def _load_clip_model(model_key, model_cfg, device):
    """
    加载 CLIP‑like 模型，返回 (model, processor)。
    - Git-RSCLIP: 使用官方方式加载（AutoModel + AutoProcessor）
    - RemoteCLIP: 保留原有加载方式
    """
    model_path = model_cfg["model_name"]
    if "remoteclip" in model_key.lower():
        model, preprocess = init_remoteclip_model(
            config.TORCH_WEIGHTS_PATH, model_path, config.IMAGE_SIZE,
            config.IMAGE_MEAN, config.IMAGE_STD, device
        )
        return model, preprocess
    elif "git-rsclip" in model_key.lower():
        model_ckpt_path = os.path.join(config.CUSTOM_CACHE_DIR, model_path)
        model = AutoModel.from_pretrained(model_ckpt_path)
        processor = AutoProcessor.from_pretrained(model_ckpt_path, use_fast=False)
        model.eval().to(device)
        return model, processor
    else:
        raise ValueError(f"Unsupported CLIP model: {model_key}")


def _load_mllm_model(model_key, model_cfg, device):
    """
    加载 CLIP‑like 模型，返回 (model, processor)。
    - Git-RSCLIP: 使用官方方式加载（AutoModel + AutoProcessor）
    - RemoteCLIP: 保留原有加载方式
    """
    model_path = model_cfg["model_name"]
    if "qwen2.5" in model_key.lower():
        model, processor = init_qwen25vl_model(config.CUSTOM_CACHE_DIR, model_path, device)
        return model, processor
    elif "qwen3-vl" in model_key.lower():
        model, processor = init_qwen3vl_model(config.CUSTOM_CACHE_DIR, model_path, device)
        return model, processor
    elif "qwen3.5" in model_key.lower():
        model, processor = init_qwen35_model(config.CUSTOM_CACHE_DIR, model_path, device)
        return model, processor
    elif "smolvlm" in model_key.lower():
        model, processor = init_smolvlm_model(config.CUSTOM_CACHE_DIR, model_path, device)
        return model, processor
    else:
        raise ValueError(f"Unsupported MLLM model: {model_key}")


def _vlfm_zero_shot_classify(model, processor, model_key, image_paths, class_names, device, batch_size=32,
                             dataset_name=""):  # 新增参数：数据集名称
    """统一的 VLFM 推理入口（新增传递dataset_name）"""
    if "remoteclip" in model_key.lower():
        return remoteclip_zero_shot_classify(model, processor, model_key, image_paths, class_names, device,
                                             batch_size, dataset_name)
    elif "git-rsclip" in model_key.lower():
        return git_rsclip_zero_shot_classify(model, processor, image_paths, class_names, device,
                                             batch_size, model_key, dataset_name)
    elif "qwen" in model_key.lower():
        return qwenvl_zero_shot_classify(model, processor, image_paths, class_names, device,
                                         batch_size, model_key, dataset_name)
    elif "smolvlm" in model_key.lower():
        return smolvlm_zero_shot_classify(model, processor, image_paths, class_names, device,
                                          batch_size, model_key, dataset_name)

    else:
        raise RuntimeError(f"未知的 模型类型: {type(model)}")


# ============================================================
# 零样本评估主函数
# ============================================================
def evaluate_vlm_zero_shot(model_key, model_cfg, image_paths, class_names, device, batch_size=32,
                           dataset_name=""):  # 新增参数：数据集名称
    model_type = model_cfg.get("type", "clip")
    print(f"  模型 {model_key} (类型: {model_type})")

    if model_type == "clip":
        model, processor = _load_clip_model(model_key, model_cfg, device)
    elif model_type == "mllm":
        model, processor = _load_mllm_model(model_key, model_cfg, device)
    else:
        raise NotImplementedError("MLLM 类型暂未实现")

    pred_labels = _vlfm_zero_shot_classify(
        model, processor, model_key, image_paths, class_names, device,
        batch_size=batch_size,
        dataset_name=dataset_name  # 新增：传递数据集名称
    )

    del model
    torch.cuda.empty_cache()
    return pred_labels


# ============================================================
# 主流程
# ============================================================
def main(dataset_path, dataset_name):
    parser = argparse.ArgumentParser(description='视觉语言模型零样本场景分类评估')
    parser.add_argument('--output', type=str, default=f'{config.output_dir}/{dataset_name}_zero_shot_results.json')
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
# 确保特征缓存目录存在
    os.makedirs(config.feature_cache_dir, exist_ok=True)

    # 加载数据集
    print(f"加载数据集: {dataset_name} from {dataset_path}")
    image_paths, true_labels, class_names = load_image_paths_and_labels(dataset_path)
    print(f"  图像数: {len(image_paths)}, 类别数: {len(class_names)}")

    # 逐个模型评估
    results = {}
    for model_key, model_cfg in tqdm(config.MODELS.items(), desc="Evaluating VLMs"):
        try:
            preds = evaluate_vlm_zero_shot(
                model_key, model_cfg,
                image_paths, class_names, device,
                batch_size=args.batch_size,
                dataset_name=dataset_name  # 新增：传递数据集名称
            )
            acc = float((preds == true_labels).mean())
            results[model_key] = {"accuracy": acc, "n_samples": len(true_labels)}
            print(f"    {model_key}: 准确率 = {acc:.4f}")
        except Exception as e:
            print(f"    {model_key} 评估失败: {e}")
            import traceback
            traceback.print_exc()

    # 保存结果
    output = {
        "dataset": dataset_name,
        "n_classes": len(class_names),
        "class_names": class_names,
        "n_images": len(image_paths),
        "prompt_template": config.CLIP_PROMPT_TEMPLATE,
        "results": results
    }
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至: {args.output}")

    # 打印汇总
    print("\n" + "=" * 60)
    print("零样本场景分类评估结果")
    print(f"{'模型':<30} {'准确率':>10}")
    print("-" * 42)
    for name, res in sorted(results.items(), key=lambda x: -x[1]['accuracy']):
        print(f"{name:<30} {res['accuracy']:>10.4f}")


# ============================================================
# 入口
# ============================================================
if __name__ == '__main__':
    dataset_names = ["UCMerced_LandUse", "AID"]
    for dataset_name in dataset_names:
        dataset_root = os.path.join(config.DATASET_DIR, dataset_name)
        main(dataset_root, dataset_name)
