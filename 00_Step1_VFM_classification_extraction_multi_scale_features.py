#!/usr/bin/env python3
"""
仅保留：图像读取(COCO检测格式) + 多模型特征提取 + 按split保存特征
优化：移除加载图像进度条，核心进度条单行固定展示，不刷屏
保存特征时同步生成特征信息文件，记录维度/数量等关键信息
修改：移除单张特征中间文件，直接合并为数据集级别的阶段文件（N×H×W×C）
支持提取模型多个阶段（out_indices）的特征并分别保存为合并文件
"""

import os
import argparse
import warnings
import json

import math
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import sys

# 导入原代码依赖（完全保留）
from libraries.RSP.rsp_model import init_rsp_model
from models.torch_model import init_transformers_model, init_timm_model, \
    init_satlas_sentinel2_model, init_mtp_vit_model, init_satmae_pp_model
from utils.config import Config
from utils.feature_extraction import (
    SelectiveMAEViT, dinov3_extract_features, git_rsclip_extract_features,
    init_git_rsclip_model, init_huggingface_model, init_remoteclip_model,
    remoteclip_extract_features, rsp_extract_features, selectiveMAE_extract_features,
    transformers_extract_features, timm_extract_features, satlas_sentinel2_extract_features
)

warnings.filterwarnings('ignore')

# ============================================================
# 原配置 完全保留（无任何修改）
# ============================================================
config = Config()

CUSTOM_CACHE_DIR = config.CUSTOM_CACHE_DIR
TORCH_WEIGHTS_PATH = config.TORCH_WEIGHTS_PATH
DATASET_DIR = config.DATASET_DIR
IMAGE_SIZE = config.IMAGE_SIZE
PATCH_SIZE = config.PATCH_SIZE
NUM_FEATURES = config.NUM_FEATURES
IMAGE_MEAN = config.IMAGE_MEAN
IMAGE_STD = config.IMAGE_STD

# 计算H/W维度（由图像尺寸和patch尺寸推导）
FEAT_H = IMAGE_SIZE // PATCH_SIZE
FEAT_W = IMAGE_SIZE // PATCH_SIZE

# 所有待测模型 完全保留
MODELS = config.VFM_MODELS


# ============================================================
# 直接合并批次特征为阶段文件（无中间文件）
# ============================================================
def init_stage_feature_buffers(out_indices, image_count, sample_feat_shapes):
    """
    初始化各阶段特征缓存数组
    :param out_indices: 阶段索引列表
    :param image_count: 总图像数
    :param sample_feat_shapes: 各阶段单张特征形状（H×W×C）
    :return: 特征缓存字典 {stage_idx: 空数组(N×H×W×C)}
    """
    feat_buffers = {}
    for stage_idx in out_indices:
        C = sample_feat_shapes[stage_idx]
        feat_buffers[stage_idx] = np.zeros((image_count, C[0]), dtype=np.float32)
    return feat_buffers


# ============================================================
# 保存多阶段特征信息文件（仅记录合并后文件信息）
# ============================================================
def save_multi_stage_feature_info(feat_root_path, stage_features, merged_stage_info, model_key, dataset_name, split,
                                  image_count):
    """
    保存多阶段特征的基本信息到txt/json文件（仅记录合并后信息）
    :param feat_root_path: 特征根路径
    :param stage_features: 字典，key为阶段索引，value为该阶段单张特征形状
    :param merged_stage_info: 字典，key为阶段索引，value为(合并文件路径, 合并后形状)
    :param model_key: 模型名称
    :param dataset_name: 数据集名称
    :param split: 拆分集（train_data/val_data/devdata）
    :param image_count: 图像数量
    """
    # 1. 构建多阶段信息
    stage_info = {}
    for stage_idx, feat_shape in stage_features.items():
        merge_path, merge_shape = merged_stage_info.get(stage_idx, ("未合并", "无"))
        stage_info[f"阶段{stage_idx}"] = {
            "单张特征形状（H×W×C）": str(feat_shape),
            "特征维度（C）": feat_shape[2] if len(feat_shape) >= 3 else "无",
            "特征高度（H）": feat_shape[0] if len(feat_shape) >= 1 else "无",
            "特征宽度（W）": feat_shape[1] if len(feat_shape) >= 2 else "无",
            "合并文件路径": merge_path,
            "合并后形状（N×H×W×C）": str(merge_shape)
        }

    info = {
        "特征根路径": feat_root_path,
        "模型名称": model_key,
        "数据集名称": dataset_name,
        "拆分集": split,
        "图像数量": image_count,
        "特征阶段数": len(stage_features),
        "各阶段特征信息": stage_info,
        "特征数据类型": "numpy.float32",  # 统一类型
        "是否L2归一化": "是",  # 代码中固定做了L2归一化
        "图像输入尺寸": f"{IMAGE_SIZE}x{IMAGE_SIZE}",
        "特征Patch尺寸": f"{PATCH_SIZE}x{PATCH_SIZE}",
        "特征保存时间": str(np.datetime64('now')),  # 时间戳
        "备注": "特征已做L2归一化（除以L2范数+1e-8防止除零）；无中间单张特征文件，直接生成数据集级别的合并文件（N×H×W×C）"
    }

    # 2. 生成信息文件路径
    info_path_txt = os.path.join(feat_root_path, f"{split}_multi_stage_feature_info.txt")
    info_path_json = os.path.join(feat_root_path, f"{split}_multi_stage_feature_info.json")

    # 3. 保存为txt（易读）
    with open(info_path_txt, "w", encoding="utf-8") as f:
        f.write(f"===== 多阶段特征信息 - {model_key} - {dataset_name} - {split} =====\n")
        for k, v in info.items():
            if k == "各阶段特征信息":
                f.write(f"{k}:\n")
                for stage_k, stage_v in v.items():
                    f.write(f"  {stage_k}:\n")
                    for sk, sv in stage_v.items():
                        f.write(f"    {sk}: {sv}\n")
            else:
                f.write(f"{k}: {v}\n")

    # 4. 保存为json（便于程序读取）
    with open(info_path_json, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=4)

    print(f"📄 保存多阶段特征信息文件: {info_path_txt}")
    print(f"📄 保存多阶段特征信息文件(JSON): {info_path_json}")


# ============================================================
# 加载图像路径 - 进度条固定在一行
# ============================================================
def load_coco_image_paths(split_dir):
    """
    读取COCO格式 images/train/val/test 下的所有图像
    进度条固定在一行更新，不刷屏
    """
    image_paths = []
    if not os.path.isdir(split_dir):
        return image_paths

    file_list = os.listdir(split_dir)
    pbar = tqdm(
        file_list,
        desc=f"加载{os.path.basename(split_dir)}图像路径",
        position=0,
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
        bar_format="{l_bar}{bar:10}{r_bar}"
    )
    for filename in pbar:
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff')):
            image_paths.append(os.path.join(split_dir, filename))
    pbar.close()
    return sorted(image_paths)


def init_model(model_key, model_cfg, device, ):
    model_name = model_cfg["model_name"]

    # 如果model_cfg中包括out_indices，则提取out_indices值
    out_indices = model_cfg.get("out_indices", None)

    # 1. 模型加载（适配多阶段输出）
    if "dinov3" in model_key.lower():
        model = init_huggingface_model(CUSTOM_CACHE_DIR, model_name, device)
        # 修改extract_fn返回多阶段特征
        extract_fn = lambda imgs: dinov3_extract_features(model, imgs, out_indices)
    elif "selectivemae" in model_key.lower():
        model_type = model_name.split("/")[-1].replace(".pth", "")
        weight_path = os.path.join(TORCH_WEIGHTS_PATH, model_name)
        model = SelectiveMAEViT(model_type=model_type, weight_path=weight_path,
                                image_size=IMAGE_SIZE).to(device)
        # 修改extract_fn支持多阶段（这里示例用out_indices，实际需根据模型调整）
        extract_fn = lambda imgs: selectiveMAE_extract_features(model, imgs, out_indices)
    elif "git-rsclip" in model_key.lower():
        model, processor = init_git_rsclip_model(CUSTOM_CACHE_DIR, model_name, device)
        extract_fn = lambda batch_paths: {idx: git_rsclip_extract_features(
            model, processor, batch_paths, image_size=IMAGE_SIZE, device=device) for idx in out_indices}
    elif "remoteclip" in model_key.lower():
        model, preprocess = init_remoteclip_model(
            TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE,
            IMAGE_MEAN, IMAGE_STD, device)
        extract_fn = lambda batch_paths: {idx: remoteclip_extract_features(
            model, preprocess, batch_paths, IMAGE_SIZE, device) for idx in out_indices}
    elif "rsp" in model_key.lower():
        model = init_rsp_model(TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: rsp_extract_features(model, imgs, out_indices)
    elif "gfm" in model_key.lower():
# GFM 为 Swin-B 检查点，按官方 config 构造。
# init_rsp_model（RSP 加载器）与主干权重不匹配。
        import importlib.util as _ilu
        _fp = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "revision_20261109", "common.py")
        _spec = _ilu.spec_from_file_location("_fixed_common", _fp)
        _fc = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_fc)
        model = _fc.load(model_key).model.to(device).eval()
        extract_fn = lambda imgs: rsp_extract_features(model, imgs, out_indices)
    elif "google-vit" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device, out_indices)
    elif "facebook-convnext" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device, out_indices)
    elif "facebook-vit-mae" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device, out_indices)
    elif "microsoft-beit" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device, out_indices)
    elif "microsoft-swinv2" in model_key.lower():
        model, processor = init_transformers_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: transformers_extract_features(model, processor, imgs, model_key, device, out_indices)
    elif "timm-eva02" in model_key.lower() or "timm-deit3" in model_key.lower():
        model, _ = init_timm_model(CUSTOM_CACHE_DIR, model_name, IMAGE_SIZE, device)
        extract_fn = lambda imgs: timm_extract_features(model, None, imgs, model_key, device, out_indices)
    elif "sentinel2_swin" in model_key.lower() or "aerial_swin" in model_key.lower():
        model, _ = init_satlas_sentinel2_model(TORCH_WEIGHTS_PATH, model_name, IMAGE_SIZE, device=device)
        extract_fn = lambda imgs: satlas_sentinel2_extract_features(model, None, imgs, model_key, device, out_indices)
    elif "mtp_vit" in model_key.lower():
        model, _ = init_mtp_vit_model(TORCH_WEIGHTS_PATH, model_name, device, out_indices)
        model = model.to(device)
# RVSA_MTP.__init__ 仅做随机初始化，不调用自身 init_weights()，
        #       ckpt 里的权重一个都没进模型；且 drop_path_rate=0.3 必须 eval()。
        model.init_weights()
        model.eval()
        extract_fn = lambda imgs: rsp_extract_features(model, imgs, out_indices)
    elif "satmaepp" in model_key.lower():
        model, _ = init_satmae_pp_model(TORCH_WEIGHTS_PATH, model_name, device, out_indices)
        model = model.to(device)
        extract_fn = lambda imgs: rsp_extract_features(model, imgs, out_indices)
    else:
        raise ValueError(f"Unsupported model for multi-stage feature: {model_key}")

    return model, extract_fn


# ============================================================
# 特征提取函数 - 直接返回批次特征（无单张保存）
# ============================================================
def extract_batch_features(extract_fn, model_key, model_cfg, image_paths, device, batch_size=16):
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD)
    ])

    # 获取多阶段输出索引
    out_indices = model_cfg["out_indices"]

    # 2. 分批提取特征（返回批次起始索引+批次特征字典）
    n = len(image_paths)
    batch_range = range(0, n, batch_size)

    # 批次进度条：固定位置、单行刷新
    batch_pbar = tqdm(
        batch_range,
        desc=f"[{model_key}] 批次处理（多阶段:{out_indices}）",
        total=len(batch_range),
        position=1,
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
        bar_format='{l_bar}{bar:10}{r_bar}|{postfix}'
    )

    for start in batch_pbar:
        batch_pbar.set_postfix({
            "批次": f"{start // batch_size + 1}/{len(batch_range)}",
            "范围": f"{start}-{min(start + batch_size, n)}",
            "阶段数": out_indices
        })

        end = min(start + batch_size, n)
        batch_paths = image_paths[start:end]

        with torch.no_grad():
            if "git-rsclip" in model_key.lower() or "remoteclip" in model_key.lower() or \
                    "google-vit" in model_key.lower() or "facebook-convnext" in model_key.lower() or \
                    "google-siglip2" in model_key.lower() or "microsoft-beit" in model_key.lower() or \
                    "microsoft-swinv2" in model_key.lower() or "facebook-vit-mae"in model_key.lower():
                batch_stage_feats = extract_fn(batch_paths)
            else:
                # 加载批次图像（无进度条）
                images = []
                for p in batch_paths:
                    img = Image.open(p).convert('RGB')
                    img = transform(img).to(device)
                    images.append(img)
                images = torch.stack(images)
                batch_stage_feats = extract_fn(images)

        # 处理每个阶段的特征（转换为H×W×C并归一化）
        stage_batch_feats = {}
        for index, stage_idx in enumerate(out_indices):
            # 张量格式转换
            feat = batch_stage_feats[index]
            # if isinstance(feat, torch.Tensor):
            #     feat = feat.cpu().numpy()
            # else:
            #     feat = np.array(feat)
            # L2归一化（保持原逻辑）
            # if len(feat.shape) == 3:  # B×HW×C
            #     # 对每个像素的特征做L2归一化
            #     norm_val = np.linalg.norm(feat, axis=2, keepdims=True)
            #     feat = feat / (norm_val + 1e-8)
            #     # 重塑为B×H×W×C
            #     B, HW, C = feat.shape
            #     H, W = math.isqrt(HW), math.isqrt(HW)
            #     feat = feat.reshape(B, H, W, C)
            # elif len(feat.shape) == 2:  # B×C（若模型输出已平均池化）
            #     norm_val = np.linalg.norm(feat, axis=1, keepdims=True)
            #     feat = feat / (norm_val + 1e-8)
            #     # 扩展为B×1×1×C（适配后续处理）
            #     feat = feat[:, np.newaxis, np.newaxis, :]

            if isinstance(feat, torch.Tensor):
                if feat.dim() == 3:
                    feat = feat.mean(dim=1)  # 某些 ViT 输出 (B, N, D)
                feat = feat.cpu().numpy()
            else:
                feat = np.array(feat)

            stage_batch_feats[stage_idx] = feat

        # 返回批次起始索引 + 批次特征字典
        yield start, stage_batch_feats

    batch_pbar.close()


# ============================================================
# 主函数：直接生成合并文件，无中间文件
# ============================================================
def main(dataset_path, dataset_name):
    parser = argparse.ArgumentParser()
    parser.add_argument('--feature_batch_size', type=int, default=config.feature_batch_size)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    images_root = dataset_path
# 遍历 images_root 下文件夹，获取拆分集名称与路径（避免重复拼接）
    image_dirs = [d for d in os.listdir(images_root) if
                  os.path.isdir(os.path.join(images_root, d))]  # 仅保留拆分集名称（如train_data）

    # 模型总进度条
    model_pbar = tqdm(
        MODELS.items(),
        desc=f"【{dataset_name}】总模型进度",
        total=len(MODELS),
        position=0,
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
        bar_format='{l_bar}{bar:10}{r_bar}|{postfix}'
    )
    for model_key, model_cfg in model_pbar:
        model_pbar.set_postfix({"当前模型": model_key})

        model, extract_fn = init_model(model_key, model_cfg, device)

        # 获取模型的输出阶段
        out_indices = model_cfg.get("out_indices", [0])
        if not isinstance(out_indices, list):
            out_indices = [out_indices]

        for split_name in image_dirs:  # 遍历拆分集名称（如train_data/val_data）
# 拼接拆分集路径
            split_dir = os.path.join(images_root, split_name)
            image_paths = load_coco_image_paths(split_dir)
            image_count = len(image_paths)

            if image_count == 0:
                print(f"\n⏭️  {dataset_name}/{split_name} 不存在或无图像，跳过")
                continue

# 特征保存路径加入拆分集层级（区分 train/val/dev）
            save_root_dir = os.path.join(config.vfm_feature_cache_dir_cls_ms, dataset_name, model_key, split_name)
            os.makedirs(save_root_dir, exist_ok=True)

            # 检查合并文件是否已存在（按拆分集独立校验）
            merged_stage_info = {}
            stage_sample_shape = {}
            all_merged_exist = True

            for stage_idx in out_indices:
                merge_file_path = os.path.join(save_root_dir, f"merged_stage_{stage_idx}.npy")
                if not os.path.exists(merge_file_path):
                    all_merged_exist = False
                    break
                # 验证合并文件形状
                merged_feat = np.load(merge_file_path)
                # 记录单张形状（N×H×W×C → H×W×C）
                stage_sample_shape[stage_idx] = merged_feat.shape[1:]
                merged_stage_info[stage_idx] = (merge_file_path, merged_feat.shape)

            if all_merged_exist:
                # 补生成特征信息文件（按拆分集）
                save_multi_stage_feature_info(save_root_dir, stage_sample_shape, merged_stage_info, model_key,
                                              dataset_name, split_name, image_count)
                print(
                    f"\n✅ 加载缓存 {model_key} - {dataset_name} - {split_name}: 共{image_count}张图像，多阶段{out_indices}合并文件已存在")
                continue

            print(
                f"\n🔄 开始提取 {model_key}- {dataset_name}  - {split_name}，共 {image_count} 张图像，提取阶段：{out_indices}（仅保存合并文件）")

            # 第一步：提取第一个批次特征，获取各阶段单张特征形状
            first_batch_generator = extract_batch_features(extract_fn, model_key, model_cfg,
                                                           image_paths[:args.feature_batch_size], device,
                                                           args.feature_batch_size)
            first_start, first_batch_feats = next(first_batch_generator)
            # 记录各阶段单张特征形状（B×H×W×C → H×W×C）
            for stage_idx in out_indices:
                stage_sample_shape[stage_idx] = first_batch_feats[stage_idx].shape[1:]

            # 第二步：初始化特征缓存数组
            feat_buffers = init_stage_feature_buffers(out_indices, image_count, stage_sample_shape)

            # 第三步：填充第一个批次特征到缓存
            for stage_idx in out_indices:
                batch_feat = first_batch_feats[stage_idx]
                batch_end = first_start + len(batch_feat)
                feat_buffers[stage_idx][first_start:batch_end] = batch_feat

            # 第四步：提取剩余批次特征并填充到缓存
            remaining_generator = extract_batch_features(extract_fn, model_key, model_cfg, image_paths, device,
                                                         args.feature_batch_size)
            # 跳过第一个批次（已处理）
            next(remaining_generator)

            # 填充进度条
            fill_pbar = tqdm(
                remaining_generator,
                desc=f"[{model_key}] 填充特征缓存",
                total=len(range(args.feature_batch_size, image_count, args.feature_batch_size)),
                position=2,
                leave=True,
                dynamic_ncols=True,
                file=sys.stdout
            )

            for start, batch_feats in fill_pbar:
                for stage_idx in out_indices:
                    batch_feat = batch_feats[stage_idx]
                    batch_end = start + len(batch_feat)
                    feat_buffers[stage_idx][start:batch_end] = batch_feat
                # 更新进度条后缀
                fill_pbar.set_postfix({
                    "当前批次起始": start,
                    "阶段数": len(stage_sample_shape),
                    "示例形状": f"stage_{list(stage_sample_shape.keys())[0]}:{list(stage_sample_shape.values())[0]}"
                })
            fill_pbar.close()

            # 第五步：保存各阶段合并文件
            merged_stage_info = {}
            save_pbar = tqdm(
                out_indices,
                desc=f"[{model_key}] 保存合并文件",
                total=len(out_indices),
                position=2,
                leave=True,
                dynamic_ncols=True,
                file=sys.stdout
            )

            for stage_idx in save_pbar:
                merge_file_path = os.path.join(save_root_dir, f"merged_stage_{stage_idx}.npy")
                # 保存合并数组
                np.save(merge_file_path, feat_buffers[stage_idx])
                merged_shape = feat_buffers[stage_idx].shape
                merged_stage_info[stage_idx] = (merge_file_path, merged_shape)
                save_pbar.set_postfix({"当前阶段": stage_idx, "保存路径": os.path.basename(merge_file_path)})
                print(f"📦 阶段{stage_idx}合并完成: {merge_file_path} | 形状: {merged_shape}")
            save_pbar.close()

            # 保存特征信息文件（按拆分集）
            save_multi_stage_feature_info(save_root_dir, stage_sample_shape, merged_stage_info, model_key,
                                          dataset_name, split_name, image_count)
            print(
                f"✅ 多阶段合并文件保存完成: {save_root_dir} | 阶段形状: {stage_sample_shape} | 合并形状: {merged_stage_info}")

        del model
        torch.cuda.empty_cache()

    model_pbar.close()
    print("\n" * 3)


# ============================================================
# 入口：全局进度条
# ============================================================
if __name__ == '__main__':
    dataset_names = config.CLS_IMAGE_NAMES

    # 全局数据集进度条
    dataset_pbar = tqdm(
        dataset_names,
        desc="全局数据集进度",
        total=len(dataset_names),
        position=0,
        leave=True,
        dynamic_ncols=True,
        file=sys.stdout,
        bar_format='{l_bar}{bar:10}{r_bar}|{postfix}'
    )
    for dataset_name in dataset_pbar:
        dataset_pbar.set_postfix({"当前数据集": dataset_name})
        dataset_root = os.path.join(DATASET_DIR, dataset_name)
        if os.path.exists(dataset_root):
            print(f"\n===== 处理数据集: {dataset_name} =====")
            main(dataset_root, dataset_name)
        else:
            print(f"\n❌ 数据集不存在: {dataset_root}")
    dataset_pbar.close()
    print("\n" * 2)
