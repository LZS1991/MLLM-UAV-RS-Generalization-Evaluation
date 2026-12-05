import numpy as np
from skimage.segmentation import slic
from sklearn.metrics import adjusted_rand_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# 示例数据（占位）
# 假设您已获取密集特征图（H, W, C）和真实分割图（H, W）
# 示例数据
# feature_map = np.load("your_feature_map.npy")  # 形状: (H, W, 64)
# seg_map = np.load("your_seg_map.npy")          # 形状: (H, W)  (真实分割标签)
feature_map = np.random.randn(200, 200, 64)  # 200x200特征图，64维（示例）
seg_map = np.random.randint(0, 5, (200, 200))  # 5类分割图（示例）
# 示例数据结束

# 步骤1: 应用SLIC超像素分割（保留空间位置，不裁剪图像）
segments = slic(
    np.random.randint(0, 255, (200, 200, 3)),  # 用随机RGB图生成超像素
    n_segments=50, 
    compactness=10, 
    sigma=1
)

# 步骤2: 计算超像素内方差（语义一致性指标）
intra_var = 0
unique_segments = np.unique(segments)
for seg_id in unique_segments:
    mask = (segments == seg_id)
    seg_features = feature_map[mask]  # 该超像素区域的特征
    var = np.var(seg_features, axis=0).mean()  # 沿特征维度的方差均值
    intra_var += var
intra_var /= len(unique_segments)

# 步骤3: 计算相邻超像素差异（边界清晰度指标）
adjacent_diff = 0
adjacent_pairs = set()
for i in range(200):
    for j in range(200):
        if i > 0 and segments[i, j] != segments[i-1, j]:
            pair = tuple(sorted((segments[i, j], segments[i-1, j])))
            adjacent_pairs.add(pair)
        if j > 0 and segments[i, j] != segments[i, j-1]:
            pair = tuple(sorted((segments[i, j], segments[i, j-1])))
            adjacent_pairs.add(pair)

# 计算相邻超像素的特征中心差异
seg_centers = {}
for seg_id in unique_segments:
    mask = (segments == seg_id)
    seg_centers[seg_id] = feature_map[mask].mean(axis=0)
    
for seg1, seg2 in adjacent_pairs:
    diff = np.linalg.norm(seg_centers[seg1] - seg_centers[seg2])
    adjacent_diff += diff
adjacent_diff /= len(adjacent_pairs)

# 步骤4: 计算无监督聚类ARI分数（与真实分割匹配度）
flat_features = feature_map.reshape(-1, 64)  # (H*W, C)
kmeans = KMeans(n_clusters=np.max(seg_map) + 1, random_state=42).fit(flat_features)
cluster_labels = kmeans.labels_.reshape(200, 200)
ari = adjusted_rand_score(seg_map.flatten(), cluster_labels.flatten())

# 输出结果
print("\n语义分割任务定量指标:")
print(f"超像素内方差: {intra_var:.4f}  (值越低，语义一致性越强)")
print(f"相邻超像素差异: {adjacent_diff:.4f}  (值越高，边界越清晰)")
print(f"无监督聚类ARI分数: {ari:.4f}  (值越接近1，与真实分割匹配度越高)")