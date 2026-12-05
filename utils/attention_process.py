from collections import defaultdict
import numpy as np

def compute_attention_distance(attn_weights, patch_size=14, grid_size=16):
    """
    计算CLS token对各patch注意力的2D空间距离

    Args:
        attn_weights: (B, H, N+1, N+1) 或取CLS行 (B, H, N)
                     其中 N = grid_size^2 个patch
        patch_size: ViT的patch大小（通常14或16）
        grid_size: 每边patch数量

    Returns:
        mean_distances: (B, H) 每个样本每个头的平均注意力距离（单位：patch格）
    """
    B, H, N = attn_weights.shape

    # 构建2D位置坐标网格
    positions = np.array([(i // grid_size, i % grid_size)
                          for i in range(N)])  # (N, 2) in patch-grid units

    # CLS token位置（假设在图像中心偏外）
    cls_pos = np.array([grid_size / 2, grid_size / 2])

    # 计算各patch到CLS的欧氏距离（patch格单位）
    dists = np.sqrt(np.sum((positions - cls_pos) ** 2, axis=1))  # (N,)

    mean_distances = np.zeros((B, H))
    for b in range(B):
        for h in range(H):
            weights = attn_weights[b, h, :]  # CLS对各patch的注意力
            mean_distances[b, h] = np.sum(weights * dists)

    return mean_distances


def compute_attention_entropy(attn_weights, eps=1e-10):
    """
    计算CLS注意力分布的熵

    Args:
        attn_weights: (B, H, N) CLS对各patch的注意力权重

    Returns:
        entropies: (B, H)
    """
    # 确保归一化
    attn_norm = attn_weights / (attn_weights.sum(axis=-1, keepdims=True) + eps)
    entropy = -np.sum(attn_norm * np.log(attn_norm + eps), axis=-1)  # (B, H)
    return entropy