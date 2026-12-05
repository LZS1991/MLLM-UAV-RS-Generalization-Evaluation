import os
import numpy as np
import cv2

def analyze_feature_dimensions(original_height, original_width, patch_size=14):
    """
    分析DINOv3特征提取后的维度分解
    """
    print(f"原始图像尺寸: {original_width} x {original_height}")
    print(f"Patch size: {patch_size}")
    
    # 计算理论的特征图尺寸
    h_patches = original_height // patch_size
    w_patches = original_width // patch_size
    expected_tokens = h_patches * w_patches
    
    print(f"理论特征图尺寸: {h_patches} x {w_patches}")
    print(f"理论token数量: {expected_tokens}")
    
    # DINOv3使用CLS token + register tokens
    cls_tokens = 1  # CLS token
    register_tokens = 4  # 4个register tokens
    total_special_tokens = cls_tokens + register_tokens
    
    print(f"特殊tokens数量: {total_special_tokens} (1 CLS + 4 register)")
    
    # 计算实际提取的tokens数量
    actual_tokens = expected_tokens  # 实际图像tokens数量
    total_tokens_before_extraction = expected_tokens + total_special_tokens
    extracted_tokens = actual_tokens  # 提取后只剩下图像tokens
    
    print(f"模型内部总tokens: {total_tokens_before_extraction}")
    print(f"提取后图像tokens: {extracted_tokens}")
    
    return h_patches, w_patches, extracted_tokens

def visualize_features(feature_tensor, original_size, num_channels=16, image_name=None, save_dir='feature_maps'):
    """
    使用OpenCV将特征图按列分别保存为独立的图像文件，并将其尺寸恢复到与输入图像相同
    
    Args:
        feature_tensor: 特征张量
        original_size: 原始图像尺寸 (height, width)
        num_channels: 显示的通道数
        save_dir: 保存目录
    """
    # 创建保存目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    
    if len(feature_tensor.shape) != 4 or feature_tensor.shape[0] != 1:
        raise ValueError("输入张量形状应为[1, C, H, W]")
    
    if feature_tensor.is_cuda:
        feature_tensor = feature_tensor.cpu()
        
    features = feature_tensor.squeeze(0).detach().numpy()
    num_channels = min(num_channels, features.shape[0])
    
    for i in range(num_channels):
        channel_data = features[i, :, :]
        # 使用更高品质的插值方法上采样到原始图像尺寸
        upsampled_data = cv2.resize(channel_data, (original_size[1], original_size[0]), interpolation=cv2.INTER_CUBIC)
        normalized_data = cv2.normalize(upsampled_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # 应用伪彩色映射
        colored_data = cv2.applyColorMap(normalized_data, cv2.COLORMAP_VIRIDIS)
        save_path = os.path.join(save_dir, f'feature_column_{image_name}_{i+1}.png')
        # 使用更高的质量保存PNG图像
        cv2.imwrite(save_path, colored_data, [cv2.IMWRITE_PNG_COMPRESSION, 1])

def visualize_strongest_activations(feature_tensor, original_size, top_k=9, image_name=None, save_dir='strongest_activations'):
    """
    使用OpenCV将最强激活的通道分别保存为独立的图像文件，并将其尺寸恢复到与输入图像相同
    
    Args:
        feature_tensor: 特征张量
        original_size: 原始图像尺寸 (height, width)
        top_k: 显示的最强激活通道数
        save_dir: 保存目录
    """
    # 创建保存目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    
    if feature_tensor.is_cuda:
        feature_tensor = feature_tensor.cpu()
    features = feature_tensor.squeeze(0).detach().numpy()
    channel_strengths = np.mean(np.abs(features), axis=(1, 2))
    strongest_indices = np.argsort(channel_strengths)[-top_k:][::-1]
    
    for idx, channel_idx in enumerate(strongest_indices):
        if idx >= top_k:
            continue
            
        channel_data = features[channel_idx, :, :]
        # 使用更高品质的插值方法上采样到原始图像尺寸
        upsampled_data = cv2.resize(channel_data, (original_size[1], original_size[0]), interpolation=cv2.INTER_CUBIC)
        normalized_data = cv2.normalize(upsampled_data, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        
        # 应用伪彩色映射
        colored_data = cv2.applyColorMap(normalized_data, cv2.COLORMAP_VIRIDIS)
        save_path = os.path.join(save_dir, f'strongest_channel_{image_name}_{channel_idx}.png')
        # 使用更高的质量保存PNG图像
        cv2.imwrite(save_path, colored_data, [cv2.IMWRITE_PNG_COMPRESSION, 1])