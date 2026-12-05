import numpy as np
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.cluster import KMeans

# 示例数据（占位）
# 假设您已获取检测任务的PCA特征（n_targets, d）和目标信息
# 示例数据
# target_features = np.load("your_detection_features.npy")  # 形状: (n_targets, 64)
# target_boxes = np.load("your_detection_boxes.npy")        # 形状: (n_targets, 4) [x1,y1,x2,y2]
# target_labels = np.load("your_detection_labels.npy")      # 形状: (n_targets,)
# image_size = (H, W)  # 图像原始尺寸 (例如: (1024, 1024))

# 示例数据（随机生成）
target_features = np.random.randn(500, 64)  # 500个目标特征
target_boxes = np.random.rand(500, 4) * 1024  # 随机边界框 (x1,y1,x2,y2)
target_labels = np.random.randint(0, 5, 500)  # 5个类别
image_size = (1024, 1024)  # 图像尺寸
# 示例数据结束

# 步骤1: 目标中心坐标归一化（保留空间位置）
def normalize_center(boxes, img_size):
    """将边界框中心坐标归一化到[0,1]范围"""
    x1, y1, x2, y2 = boxes[:,0], boxes[:,1], boxes[:,2], boxes[:,3]
    centers_x = (x1 + x2) / 2 / img_size[0]
    centers_y = (y1 + y2) / 2 / img_size[1]
    return np.stack([centers_x, centers_y], axis=1)

center_coords = normalize_center(target_boxes, image_size)

# 步骤2: 从图像随机采样背景特征（1000个点）
def sample_background_features(image_size, n_samples=1000):
    """从图像随机采样背景区域特征（模拟背景）"""
    x = np.random.randint(0, image_size[0], n_samples)
    y = np.random.randint(0, image_size[1], n_samples)
# 用随机特征代替背景特征（使用时换成真实提取的特征）
    return np.random.randn(n_samples, target_features.shape[1])

background_features = sample_background_features(image_size)

# 步骤3: 计算目标-背景分离度（核心指标）
def calculate_target_background_separation(target_features, background_features):
    """计算目标中心与背景中心的距离"""
    target_center = np.mean(target_features, axis=0)
    background_center = np.mean(background_features, axis=0)
    return np.linalg.norm(target_center - background_center)

target_background_sep = calculate_target_background_separation(target_features, background_features)

# 步骤4: 计算同类目标一致性（同类目标特征相似度）
def calculate_intra_class_consistency(target_features, target_labels):
    """计算同类目标特征的平均距离（越小越好）"""
    unique_classes = np.unique(target_labels)
    intra_dists = []
    for cls in unique_classes:
        cls_mask = (target_labels == cls)
        cls_features = target_features[cls_mask]
        if len(cls_features) < 2:  # 跳过单个样本类别
            continue
        # 计算同类内所有特征两两距离
        dists = euclidean_distances(cls_features)
        # 取上三角平均（避免自身距离）
        intra_dists.append(dists[np.triu_indices(len(dists), k=1)].mean())
    return np.mean(intra_dists) if intra_dists else 0

intra_consistency = calculate_intra_class_consistency(target_features, target_labels)

# 步骤5: 计算异类目标差异性（不同类目标特征区分度）
def calculate_inter_class_diversity(target_features, target_labels):
    """计算不同类别中心的平均距离（越大越好）"""
    unique_classes = np.unique(target_labels)
    class_centers = []
    for cls in unique_classes:
        cls_mask = (target_labels == cls)
        class_centers.append(np.mean(target_features[cls_mask], axis=0))
    class_centers = np.array(class_centers)
    # 计算所有类别中心之间的距离
    dists = euclidean_distances(class_centers)
    # 取上三角平均（避免自身距离）
    return dists[np.triu_indices(len(dists), k=1)].mean()

inter_diversity = calculate_inter_class_diversity(target_features, target_labels)

# 输出结果
print("\n检测任务定量指标:")
print(f"目标-背景分离度: {target_background_sep:.4f}  (值越高，目标与背景区分越明显)")
print(f"同类目标一致性: {intra_consistency:.4f}  (值越低，同类目标特征越相似)")
print(f"异类目标差异性: {inter_diversity:.4f}  (值越高，不同类目标区分越明显)")