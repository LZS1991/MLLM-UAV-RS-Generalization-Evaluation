import os

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm

from utils.config import Config

config = Config()

def init_remoteclip_model(torch_weights_dir, model_name, image_size, image_mean, image_std, device):
    model_transform_name = model_name.split("/")[-1][11:-3]
    model_ckpt_path = str(os.path.join(torch_weights_dir, model_name))
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_transform_name,
        pretrained=model_ckpt_path,
        load_weights=True,
        force_image_size=image_size,
        image_mean=image_mean,
        image_std=image_std,
        device='cpu')

    model = model.eval().to(device)

    return model, preprocess


def remoteclip_zero_shot_classify(model, preprocess, model_key, image_paths, class_names, device, batch_size=32,
                                   dataset_name=""):  # 新增参数：用于命名缓存文件
    """RemoteCLIP 原有推理逻辑（保持不变，新增特征保存）"""
    class_texts = [config.CLIP_PROMPT_TEMPLATE.replace("{class}", cls) for cls in class_names]

    # 获取官方tokenizer（匹配模型名称）
    if "ViT-L-14" in model_key:
        tokenizer = open_clip.get_tokenizer("ViT-L-14")
    elif "ViT-B-32" in model_key:
        tokenizer = open_clip.get_tokenizer("ViT-B-32")
    elif "RN50" in model_key:
        tokenizer = open_clip.get_tokenizer("RN50")
    else:
        raise ValueError(f"Unsupported RemoteCLIP model name: {model_key}")

    # 官方方式编码文本
    text = tokenizer(class_texts).to(device)
    with torch.no_grad(), torch.cuda.amp.autocast():
        text_features = model.encode_text(text)
        text_features /= text_features.norm(dim=-1, keepdim=True)  # 官方归一化

# 初始化特征收集列表
    all_image_features = []
    all_preds = []

    # 2. 图像批量处理（对齐官方：使用open_clip preprocess）
    for i in tqdm(range(0, len(image_paths), batch_size), desc="RemoteCLIP batch"):
        batch_paths = image_paths[i:i + batch_size]
        batch_images = []

        # 加载并使用官方preprocess预处理图像
        for p in batch_paths:
            img = Image.open(p).convert('RGB')
            batch_images.append(preprocess(img))
        images = torch.stack(batch_images).to(device)

        # 3. 图像特征编码（对齐官方逻辑）
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features = model.encode_image(images)
            image_features /= image_features.norm(dim=-1, keepdim=True)  # 官方归一化
            all_image_features.append(image_features.cpu().numpy())  # 新增：收集批次图像特征

            # 4. 相似度计算（官方核心逻辑）
            text_probs = (100.0 * image_features @ text_features.T).softmax(dim=-1)
            preds = text_probs.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds)

# 保存特征
    os.makedirs(config.feature_cache_dir, exist_ok=True)
    # 拼接所有图像特征
    all_image_features = np.concatenate(all_image_features, axis=0).astype(np.float32)
    # 保存图像特征
    img_feat_path = os.path.join(config.feature_cache_dir, f"{model_key}_{dataset_name}_image_feat.npy")
    np.save(img_feat_path, all_image_features)
    print(f"  RemoteCLIP 图像特征已保存至: {img_feat_path} (shape: {all_image_features.shape})")
    # 保存文本特征
    text_feat_path = os.path.join(config.feature_cache_dir, f"{model_key}_{dataset_name}_text_feat.npy")
    np.save(text_feat_path, text_features.cpu().numpy().astype(np.float32))
    print(f"  RemoteCLIP 文本特征已保存至: {text_feat_path} (shape: {text_features.shape})")

    return np.array(all_preds)