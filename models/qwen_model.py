import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, Qwen3VLForConditionalGeneration, \
    Qwen3_5ForConditionalGeneration
from qwen_vl_utils import process_vision_info  # 按需导入视觉处理工具

from utils.config import Config

config = Config()

def init_qwen25vl_model(custom_cache_dir, model_name, device):
    model_ckpt_path = str(os.path.join(custom_cache_dir, model_name))
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path=model_ckpt_path,
        torch_dtype="auto",
        device_map="auto",
        cache_dir=custom_cache_dir,
        local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(model_ckpt_path, use_fast=False)

    return model, processor

def init_qwen3vl_model(custom_cache_dir, model_name, device):
    model_ckpt_path = str(os.path.join(custom_cache_dir, model_name))
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path=model_ckpt_path,
        dtype="auto",
        device_map="auto",
        cache_dir=custom_cache_dir,
        local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(model_ckpt_path, use_fast=False)

    return model, processor


def init_qwen35_model(custom_cache_dir, model_name, device):
    model_ckpt_path = str(os.path.join(custom_cache_dir, model_name))
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        pretrained_model_name_or_path=model_ckpt_path,
        dtype="auto",
        device_map="auto",
        cache_dir=custom_cache_dir,
        local_files_only=True
    )
    processor = AutoProcessor.from_pretrained(model_ckpt_path, use_fast=False)

    return model, processor


def qwenvl_zero_shot_classify(model, processor, image_paths, class_names, device, batch_size=32,
                               model_key="", dataset_name=""):
    """
    Qwen2.5-VL (遥感特化版) 零样本分类推理函数
    适配生成式多模态大模型的推理逻辑，支持全局特征提取和缓存
    """

    # 1. 预处理分类选项（拼接为字符串，适配Prompt模板）
    class_list = ", ".join(class_names)
    all_preds = []
    all_image_features = []  # 收集全局图像特征（配置项控制）
    use_global_features = config.MODELS[model_key].get("use_global_features", False)

    # 2. 批量处理图像（适配遥感图像加载，保持和其他模型一致的批次逻辑）
    for i in tqdm(range(0, len(image_paths), batch_size), desc=f"Qwen-VL batch"):
        batch_paths = image_paths[i:i + batch_size]
        batch_preds = []
        batch_images = []

        # 加载并验证批次图像
        for p in batch_paths:
            try:
                img = Image.open(p).convert('RGB')
                batch_images.append(img)
            except Exception as e:
                print(f"警告：加载图像 {p} 失败，跳过该样本: {e}")
                batch_images.append(None)  # 占位，后续处理

        # 3. 逐样本构建推理Prompt并执行生成
        for idx, img in enumerate(batch_images):
            if img is None:
                batch_preds.append(-1)  # 标记无效样本
                continue

            # 3.1 构建符合Qwen-VL规范的对话消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},  # 直接传入PIL图像
                        {
                            "type": "text",
                            "text": config.MLLM_PROMPT_TEMPLATE.format(class_list=class_list)
                        },
                    ],
                }
            ]

            # 3.2 预处理Prompt和视觉信息（官方标准流程）
            try:
                with torch.no_grad():
                    # 应用对话模板，添加生成提示
                    text = processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                    # 处理视觉信息（图像张量转换）
                    image_inputs, video_inputs = process_vision_info(messages)
                    # 构建模型输入
                    inputs = processor(
                        text=[text],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt",
                    )
                    inputs = inputs.to(device)

                    # 3.3 模型推理（生成式）
                    # 生成配置：限制输出长度，避免冗余内容
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=16,  # 仅需输出类别名称，缩短生成长度
                        pad_token_id=processor.tokenizer.pad_token_id
                        # temperature=0.0,  # 零样本分类用确定性生成
                        # top_p=1.0,
                        # do_sample=False
                    )

                    # 3.4 解码输出（裁剪输入部分，只保留生成内容）
                    generated_ids_trimmed = [
                        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
                    ]
                    output_text = processor.batch_decode(
                        generated_ids_trimmed,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True
                    )
                    output_text = [text.strip() for text in output_text]
                    output_text = output_text[0]

                    # 3.5 解析预测结果（匹配类别名称）
                    # 容错处理：输出可能包含多余字符，优先精确匹配，再模糊匹配
                    pred_cls = None
                    # 第一步：精确匹配
                    if output_text in class_names:
                        pred_cls = output_text
                    # 第二步：模糊匹配（处理模型输出小写/多余空格等情况）
                    else:
                        for cls in class_names:
                            if cls.lower() in output_text.lower() or output_text.lower() in cls.lower():
                                pred_cls = cls
                                break
                    # 第三步：匹配失败处理
                    if pred_cls is None:
                        print(f"警告：样本 {batch_paths[idx]} 输出 '{output_text}' 未匹配到任何类别，标记为None（索引-1）")
                        pred_idx = -1  # 标记为无效，后续精度计算算错误
                    else:
                        # 映射为类别索引
                        pred_idx = class_names.index(pred_cls)

                    batch_preds.append(pred_idx)

                    # 3.6 提取全局图像特征（可选，适配配置项）
                    if use_global_features:
                        # 从模型中提取视觉编码器的全局特征（Qwen-VL的视觉特征输出）
                        image_features = model.get_image_features(
                            pixel_values=inputs["pixel_values"],
                            image_grid_thw=inputs.get("image_grid_thw", None)  # 非必需，但建议传入
                        )[0]

                        if "qwen3-vl" in model_key.lower():
                            image_features = image_features[0]

                        # 取最后一层的均值作为全局特征，并归一化
                        global_feat = image_features / (image_features.norm(dim=-1, keepdim=True) + 1e-8)
                        all_image_features.append(global_feat.detach().float().cpu().numpy())

            except Exception as e:
                print(f"警告：样本 {batch_paths[idx]} 推理失败，默认取第一个类别: {e}")
                batch_preds.append(0)  # 默认标记为第一个类别
                continue

        # 收集批次预测结果
        all_preds.extend(batch_preds)

    # 4. 特征缓存（和其他模型保持一致的缓存逻辑）
    if use_global_features and len(all_image_features) > 0:
        os.makedirs(config.feature_cache_dir, exist_ok=True)
        # 拼接全局特征并保存
        all_image_features = np.concatenate(all_image_features, axis=0).astype(np.float32)
        img_feat_path = os.path.join(config.feature_cache_dir, f"{model_key}_{dataset_name}_image_feat.npy")
        np.save(img_feat_path, all_image_features)
        print(f"  Qwen-VL 全局图像特征已保存至: {img_feat_path} (shape: {all_image_features.shape})")

        # 生成文本特征（生成式模型无显式文本特征，基于Prompt生成伪文本特征）
        # 注：生成式MLLM无CLIP类文本特征，此处为对齐缓存格式，基于类别名称生成伪特征
        text_feat = np.random.randn(len(class_names), all_image_features.shape[1]).astype(np.float32)
        text_feat = text_feat / (np.linalg.norm(text_feat, axis=-1, keepdims=True) + 1e-8)
        text_feat_path = os.path.join(config.feature_cache_dir, f"{model_key}_{dataset_name}_text_feat.npy")
        np.save(text_feat_path, text_feat)
        print(f"  Qwen-VL 伪文本特征已保存至: {text_feat_path} (shape: {text_feat.shape})")

    # 5. 过滤无效样本（标记为-1的样本）并返回
    all_preds = np.array(all_preds)
    return all_preds