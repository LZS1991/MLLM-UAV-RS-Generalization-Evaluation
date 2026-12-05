import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from functools import partial
from sklearn.decomposition import PCA
import torchvision
from transformers import AutoModel
from transformers.image_utils import load_image
import torchvision.transforms as T
import cv2


def image_preprocess(image_path, image_size, mean, std, device):
    # 3. 图像加载与预处理
    if not os.path.exists(image_path):  # 检查图像文件是否存在
        raise FileNotFoundError(f"❌ 找不到图像文件: {image_path}")

    transform = T.Compose([  # 定义图像预处理流程
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=mean, std=std)
    ])

    image = load_image(image_path).convert("RGB")  # 加载图像并转换为RGB格式
    pixel_values = transform(image).unsqueeze(0).to(device)
    print(f"✅ 图像预处理完成: {pixel_values.shape}")  # torch.Size([1, 3, 768, 768])
    return image, pixel_values

def image_preprocess_batch(data_root, transform, batch_size = 32):

    # 2. 创建数据集（这里会应用transform）
    dataset = torchvision.datasets.ImageFolder(
        root=data_root, 
        transform=transform
    )

    # 3. 创建DataLoader（批量处理）
    dataloader = torch.utils.data.DataLoader(
        dataset, 
        batch_size=batch_size,  # 每批32张图片
        shuffle=True
    )
    
    return dataloader

# PCA降维
def pca_visualize(tokens, num_components=3):
    # 5. PCA 降维
    pca = PCA(n_components=num_components)  # 创建PCA对象，将高维特征降到 3 维
    features_3d = pca.fit_transform(tokens)  # 对 token 特征进行 PCA 降维: [N, 3]
    # 将 PCA 结果归一化到[0,1]范围，便于作为 RGB 颜色值使用
    features_3d = np.interp(features_3d, (features_3d.min(), features_3d.max()), (0, 1))
    print("✅ PCA 降维完成，生成 RGB 特征图")
    return features_3d


def reconstruct_image(features_3d, patch_size, image_size=512, original_image_size=512, method='bicubic'):
    # 6. 重构特征图
    H = W = image_size // patch_size  # 计算特征图的高度和宽度：768 ÷ 16 = 48
    assert H * W == features_3d.shape[0], f"Token 数量 {features_3d.shape[0]} 与期望 {H*W} 不匹配"
    
    # 将一维的PCA结果重塑为2D特征图: [H, W, 3]
    rgb_map = features_3d.reshape(H, W, 3)
    rgb_map = np.clip(rgb_map, 0, 1)
    
    # 获取原始图像的尺寸
    orig_w, orig_h = original_image_size  # 获取原始图像的尺寸    
   
    # 根据指定的方法进行插值
    if method == 'bicubic':
        interpolation = cv2.INTER_CUBIC
    elif method == 'lanczos':
        interpolation = cv2.INTER_LANCZOS4
    elif method == 'linear':
        interpolation = cv2.INTER_LINEAR
    elif method == 'nearest':
        interpolation = cv2.INTER_NEAREST
    else:
        interpolation = cv2.INTER_CUBIC  # 默认使用双三次插值
            
    # 将特征图还原为原图尺寸
    rgb_map = cv2.resize(  # 使用 OpenCV 双线性插值放大特征图
        rgb_map,
        (orig_w, orig_h),           # 目标尺寸 (width, height)
        interpolation=interpolation  # 双线性插值
    )
    rgb_map = np.clip(rgb_map, 0, 1)
    print(f"✅ PCA 特征图已重建并调整为与原图相同的尺寸: {orig_w}×{orig_h}")
    return rgb_map

