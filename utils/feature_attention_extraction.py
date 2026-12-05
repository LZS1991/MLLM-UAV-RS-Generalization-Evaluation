import os
import types
from functools import partial
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as transforms
from timm.utils import AttentionExtract
from transformers.image_utils import load_image
from qwen_vl_utils import process_vision_info
from utils.config import Config
from utils.math_tools import is_perfect_square_binary

config = Config()
IMAGE_SIZE = config.IMAGE_SIZE
IMAGE_MEAN = config.IMAGE_MEAN
IMAGE_STD = config.IMAGE_STD


def image_transform(image_path, image_size=IMAGE_SIZE, image_mean=IMAGE_MEAN, image_std=IMAGE_STD, device=None):
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=image_mean, std=image_std),
    ])

    img = load_image(image_path).convert("RGB")  # 加载图像并转换为RGB格式
    img = transform(img).to(device)
    return img


def feature_extraction_preprocess(image_path, model_name, model, processor, image_size=IMAGE_SIZE,
                                  image_mean=IMAGE_MEAN, image_std=IMAGE_STD, device=None):
    """加载模型并提取特征 (需根据实际模型替换)"""
    image = image_transform(image_path, image_size=image_size, image_mean=image_mean, image_std=IMAGE_STD,
                            device=device)
    inputs = torch.stack([image, ])  # 添加批次维度
    # 实际模型加载逻辑
    if "dinov3-vit" in model_name.lower():
        outputs = dinov3_extract_features(model, inputs)
    elif "selectivemae" in model_name.lower():
        outputs = selectiveMAE_extract_features(model, inputs, 11)
    elif "qwen2.5-vl" in model_name.lower():
        outputs = qwenvl_extract_features(model, processor, [image_path, ], IMAGE_SIZE, device)
    elif "git-rsclip" in model_name.lower():
        outputs = git_rsclip_extract_features(model, processor, [image_path, ], IMAGE_SIZE, device)
    elif "remoteclip" in model_name.lower():
        outputs = remoteclip_extract_features(model, processor, [image_path, ], IMAGE_SIZE, device)
    elif "rsp" in model_name.lower():
        outputs = rsp_extract_features(model, inputs)
    elif "satlas" in model_name.lower():
        with torch.no_grad():  # 禁用梯度计算
            outputs = model.features(inputs)
            outputs = outputs.reshape(outputs.size(0), -1, outputs.size(3))
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # ====== 在转换为numpy之前检查维度 ======
    if isinstance(outputs, torch.Tensor) and outputs.dim() == 3:
        outputs = outputs.mean(dim=1)  # 空间维度平均

    # 确保是二维张量
    if outputs.dim() != 2:
        raise ValueError(f"Expected 2D features, got {outputs.dim()}D")

    if isinstance(outputs, torch.Tensor):
        features = outputs.cpu().numpy()  # 正确转换
    else:
        features = outputs  # 如果已经是 numpy (罕见情况)
    features = features / np.linalg.norm(features, axis=1, keepdims=True)  # L2归一化

    # 释放模型显存
    del model
    torch.cuda.empty_cache()

    return features


def enable_attention_output(attn_module):
    """
    替换 Attention 模块的 forward，使其始终返回注意力矩阵。
    返回原始的 forward 函数，以便后续恢复。
    """
    original_forward = attn_module.forward

    def forward_with_attn(self, x, need_weights=True, attn_mask=None):
        # 强制 need_weights=True，其他原样传递
        return original_forward(x, need_weights=True, attn_mask=attn_mask)

    # 将新函数绑定到该模块实例上，保证 self 正确传递
    attn_module.forward = types.MethodType(forward_with_attn, attn_module)
    return original_forward


def disable_attention_output(attn_module, original_forward):
    """恢复原始 forward"""
    attn_module.forward = types.MethodType(original_forward, attn_module)


def selectiveMAE_extract_features(model, pixel_values, out_indices=None):
    # 存储所有层的注意力
    attention_extractor = AttentionExtract(model.selective_mae_vit)
    # 4. 特征提取
    with torch.no_grad():  # 禁用梯度计算
        outputs = attention_extractor(pixel_values)

# 将 all_attentions 转为 tuple
    all_attentions = []
    for name, tensor in outputs.items():
        # 添加tensor
        all_attentions.append(tensor)

    return all_attentions


def dinov3_extract_features(model, pixel_values, out_indices=None):
    # 4. 特征提取
    with torch.no_grad():  # 禁用梯度计算
        outputs = model(pixel_values=pixel_values, output_hidden_states=True)

    # DINOv3输出处理：丢弃 CLS (1) + 4 个 register token
    all_attentions = outputs.attentions  # 长度 = 12 (ViT-B 有 12 层) 每层形状: [B, H, N, N]

    return all_attentions


def qwenvl_extract_features(model, processor, image_paths, image_size, device):
    contents = []
    for image_path in image_paths:
        contents.append({
            "type": "image", "image": image_path, "resized_height": image_size, "resized_width": image_size
        })
    dummy_text = "Describe this image in detail."
    contents.append({"type": "text", "text": dummy_text}, )
    messages = [{"role": "user", "content": contents}]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        padding=False,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        image_embeds = model.get_image_features(
            pixel_values=inputs['pixel_values'],
            image_grid_thw=inputs['image_grid_thw'],
        )
        inputs_embeds = model.get_input_embeddings()(inputs['input_ids'])
        image_embeds = torch.cat(image_embeds, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
        print(f"✅ 提取 Qwen2.5VL 特征维度: {image_embeds.shape}")

    return image_embeds


def git_rsclip_extract_features(model, processor, image_paths, image_size, device):
    inputs = processor(images=image_paths, return_tensors="pt").to(device)

    # 提取图像特征
    with torch.no_grad():
        outputs = model(**inputs)
        last_hidden_state = outputs.last_hidden_state

    print(f"✅ 提取 Git-RSCLIP 特征维度: {last_hidden_state.shape}")
    return last_hidden_state


def remoteclip_extract_features(model, preprocess, image_paths, image_size, device):
    batch_images_tensor = torch.stack(
        [preprocess(Image.open(batch_image)) for batch_image in image_paths])
    batch_images_tensor = batch_images_tensor.to(device)
    with torch.inference_mode():
        intermediate_features = model.forward_intermediates(batch_images_tensor)
        image_intermediates = intermediate_features["image_intermediates"]
        outputs = image_intermediates[-1]

    outputs = outputs.permute(0, 2, 3, 1).reshape(outputs.size(0), -1, outputs.size(1))
    outputs = outputs.squeeze(0)

    print(f"✅ 提取 RemoteCLIP 特征维度: {outputs.shape}")
    return outputs


def rsp_extract_features(model, pixel_values, out_indices=None):
    # 4. 特征提取
    with torch.no_grad():  # 禁用梯度计算
        outputs = model.forward_features(pixel_values)
        print(f"✅ 提取 RSP模型 特征维度: {outputs.shape}")

    return outputs


def transformers_extract_features(model, processor, imgs, model_key, device, out_indices=None):
    images = [Image.open(p).convert('RGB') for p in imgs]
    inputs = processor(images=images, return_tensors="pt").to(device)  # 张量移到GPU/CPU
    with torch.no_grad():  # 推理阶段禁用梯度，节省显存
        outputs = model(**inputs, output_hidden_states=True, output_attentions=True)

    # DINOv3输出处理：丢弃 CLS (1) + 4 个 register token
    all_attentions = outputs.attentions  # 长度 = 12 (ViT-B 有 12 层) 每层形状: [B, H, N, N]

    return all_attentions


def timm_extract_features(model, processor, imgs, model_key, device, out_indices=None):
    # 存储所有层的注意力
    attention_extractor = AttentionExtract(model)
    # 4. 特征提取
    with torch.no_grad():  # 禁用梯度计算
        outputs = attention_extractor(imgs)

# 将 all_attentions 转为 tuple
    all_attentions = []
    for name, tensor in outputs.items():
        # 添加tensor
        all_attentions.append(tensor)

    return all_attentions
    # if out_indices:
    #     intermediates = model.forward_intermediates(imgs, output_fmt="NLC")[1]
    #     outputs = [intermediates[i] for i in out_indices]
    #     return outputs
    # else:
    #     output = model.forward_features(imgs)
    #     if len(output.shape) == 3:  # B×HW×C
    #         is_perfect_square = is_perfect_square_binary(output.shape[1])
    #         # 如果不是正方形
    #         if not is_perfect_square:
    #             output = output[:, 1:, :]
    #     return output


def satlas_sentinel2_extract_features(model, processor, imgs, model_key, device, out_indices=None):
    outputs = model(imgs)
    if out_indices:
        results = []
        for output in outputs:
            output = output.permute(0, 2, 3, 1).reshape(output.size(0), -1, output.size(1))
            results.append(output)
        return results
    else:
        last_hidden_state = outputs[-1]
        last_hidden_state = last_hidden_state.permute(0, 2, 3, 1).reshape(last_hidden_state.size(0), -1,
                                                                          last_hidden_state.size(1))
        return last_hidden_state


def extract_features(model, pixel_values, out_indice):
    # 4. 特征提取
    with torch.no_grad():  # 禁用梯度计算
        outputs = model(pixel_values)

    tokens = outputs[out_indice]
    # 将tokens从[1, C, H, W]转换为[N, C]
    tokens = tokens.squeeze(0).permute(1, 2, 0).reshape(-1, tokens.shape[1])

    print(f"✅ 提取 SelectiveMAE 特征维度: {tokens.shape}")
    return tokens
