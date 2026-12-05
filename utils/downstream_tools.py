import numpy as np
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score
from scipy.stats import wasserstein_distance
import numpy as np

from skimage.segmentation import slic
import cv2

def evaluate_classification_features(F_pca, labels, k_dimensions=50):
    """
    评估特征对分类任务的适配性
    
    参数:
        F_pca: PCA降维后的特征 [n_samples, n_pca_components]
        labels: 样本标签 [n_samples]
        k_dimensions: 用于评估的主成分数量
    
    返回:
        包含各项指标的字典
    """
    n_samples, n_components = F_pca.shape
    unique_labels = np.unique(labels)
    n_classes = len(unique_labels)
    
    # 使用前k个主成分进行评估
    F_k = F_pca[:, :min(k_dimensions, n_components)]
    
    # 1. 计算类内紧密度和类间分离度
    class_centers = []
    intra_distances = []
    
    for label in unique_labels:
        class_samples = F_k[labels == label]
        center = np.mean(class_samples, axis=0)
        class_centers.append(center)
        
        # 类内距离：样本到类中心的平均距离
        distances = np.linalg.norm(class_samples - center, axis=1)
        intra_distances.append(np.mean(distances))
    
    # 计算类间距离矩阵
    class_centers = np.array(class_centers)
    inter_distances = []
    for i in range(n_classes):
        for j in range(i+1, n_classes):
            dist = np.linalg.norm(class_centers[i] - class_centers[j])
            inter_distances.append(dist)
    
    avg_intra_distance = np.mean(intra_distances)
    avg_inter_distance = np.mean(inter_distances)
    discrimination_score = avg_inter_distance / avg_intra_distance if avg_intra_distance > 0 else 0
    
    # 2. 使用线性SVM在降维特征上分类
    clf = SVC(kernel='linear', random_state=42)
    cv_scores = cross_val_score(clf, F_k, labels, cv=5, scoring='accuracy')
    svm_accuracy = np.mean(cv_scores)
    
    # 3. 计算最近邻分类准确率（更简单的分类器）
    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=5)
    knn_scores = cross_val_score(knn, F_k, labels, cv=5, scoring='accuracy')
    knn_accuracy = np.mean(knn_scores)
    
    # 4. 计算类内类间距离矩阵的谱分离度（高级指标）
    from sklearn.metrics.pairwise import pairwise_distances
    W = np.zeros((n_samples, n_samples))  # 类内连接矩阵
    B = np.zeros((n_samples, n_samples))  # 类间连接矩阵
    
    # 构建邻接矩阵（简化的基于KNN的方法）
    knn_model = NearestNeighbors(n_neighbors=10).fit(F_k)
    distances, indices = knn_model.kneighbors(F_k)
    
    for i in range(n_samples):
        for j in indices[i]:
            if labels[i] == labels[j]:
                W[i, j] = np.exp(-distances[i, indices[i] == j][0] ** 2)
            else:
                B[i, j] = np.exp(-distances[i, indices[i] == j][0] ** 2)
    
    # 计算拉普拉斯矩阵和谱分离度
    D_w = np.diag(np.sum(W, axis=1))
    L_w = D_w - W
    
    # 瑞利商形式的分离度（近似）
    spectral_separation = np.trace(B) / (np.trace(L_w) + 1e-10)
    
    return {
        'avg_intra_class_distance': avg_intra_distance,
        'avg_inter_class_distance': avg_inter_distance,
        'discrimination_score': discrimination_score,
        'svm_accuracy': svm_accuracy,
        'knn_accuracy': knn_accuracy,
        'spectral_separation': spectral_separation,
        'n_classes': n_classes,
        'n_samples': n_samples
    }


# 使用示例
# results_class = evaluate_classification_features(F_pca, labels, k_dimensions=64)
# print(f"分类判别力得分: {results_class['discrimination_score']:.3f}")
# print(f"SVM分类准确率: {results_class['svm_accuracy']:.3f}")

def evaluate_detection_features(F_pca, bbox_coords, object_labels, image_ids, 
                               foreground_only=False, k_dimensions=50):
    """
    评估特征对检测任务的适配性
    
    参数:
        F_pca: PCA降维后的特征 [n_patches, n_pca_components]
        bbox_coords: 边界框坐标 [n_patches, 4] (x_min, y_min, x_max, y_max)
        object_labels: 目标类别标签 [n_patches]
        image_ids: 每个patch对应的图像ID [n_patches]
        foreground_only: 是否只评估前景目标
        k_dimensions: 用于评估的主成分数量
    
    返回:
        包含各项指标的字典
    """
    n_patches, n_components = F_pca.shape
    
    # 使用前k个主成分
    F_k = F_pca[:, :min(k_dimensions, n_components)]
    
    # 1. 目标-背景分离度（如果有背景样本）
    # 假设背景样本的object_labels为0或-1
    if not foreground_only and (-1 in object_labels or 0 in object_labels):
        bg_mask = (object_labels == -1) | (object_labels == 0)
        fg_mask = ~bg_mask
        
        if np.sum(fg_mask) > 0 and np.sum(bg_mask) > 0:
            fg_features = F_k[fg_mask]
            bg_features = F_k[bg_mask]
            
            # 计算目标与背景特征分布之间的Wasserstein距离
            # 对每个维度单独计算然后平均
            w_distances = []
            for dim in range(F_k.shape[1]):
                try:
                    w_dist = wasserstein_distance(
                        fg_features[:, dim], 
                        bg_features[:, dim]
                    )
                    w_distances.append(w_dist)
                except:
                    pass
            
            foreground_background_distance = np.mean(w_distances) if w_distances else 0
            
            # 计算目标与背景的质心距离
            fg_center = np.mean(fg_features, axis=0)
            bg_center = np.mean(bg_features, axis=0)
            centroid_distance = np.linalg.norm(fg_center - bg_center)
        else:
            foreground_background_distance = 0
            centroid_distance = 0
    else:
        foreground_background_distance = None
        centroid_distance = None
    
    # 2. 前景目标的类内一致性和类间分离度
    if foreground_only:
        fg_mask = np.ones(len(object_labels), dtype=bool)
    else:
        # 排除背景样本
        fg_mask = (object_labels != -1) & (object_labels != 0)
    
    fg_features = F_k[fg_mask]
    fg_labels = object_labels[fg_mask]
    
    if len(fg_features) > 0 and len(np.unique(fg_labels)) > 1:
        # 类内类间分离度指标
        silhouette = silhouette_score(fg_features, fg_labels)
        calinski_harabasz = calinski_harabasz_score(fg_features, fg_labels)
        
        # 计算类内紧密度和类间分离度
        unique_fg_labels = np.unique(fg_labels)
        fg_intra_distances = []
        fg_inter_distances = []
        fg_class_centers = []
        
        for label in unique_fg_labels:
            class_samples = fg_features[fg_labels == label]
            center = np.mean(class_samples, axis=0)
            fg_class_centers.append(center)
            
            # 类内距离
            distances = np.linalg.norm(class_samples - center, axis=1)
            fg_intra_distances.append(np.mean(distances))
        
        fg_class_centers = np.array(fg_class_centers)
        for i in range(len(unique_fg_labels)):
            for j in range(i+1, len(unique_fg_labels)):
                dist = np.linalg.norm(fg_class_centers[i] - fg_class_centers[j])
                fg_inter_distances.append(dist)
        
        fg_avg_intra = np.mean(fg_intra_distances) if fg_intra_distances else 0
        fg_avg_inter = np.mean(fg_inter_distances) if fg_inter_distances else 0
        fg_discrimination = fg_avg_inter / (fg_avg_intra + 1e-10)
    else:
        silhouette = 0
        calinski_harabasz = 0
        fg_discrimination = 0
    
    # 3. 空间上下文保持能力（对于检测很重要）
    # 计算相邻目标（在图像空间上接近）在特征空间的相似度
    spatial_context_score = 0
    if bbox_coords is not None and len(bbox_coords) == len(F_k):
        # 计算每个目标的中心点
        centers = np.array([
            [(bbox_coords[i, 0] + bbox_coords[i, 2]) / 2,
             (bbox_coords[i, 1] + bbox_coords[i, 3]) / 2]
            for i in range(len(bbox_coords))
        ])
        
        # 计算空间距离矩阵
        spatial_dist_matrix = squareform(pdist(centers, 'euclidean'))
        
        # 计算特征距离矩阵
        feature_dist_matrix = squareform(pdist(F_k, 'cosine'))
        
        # 计算空间距离和特征距离的相关系数
        # 理想情况下，空间上接近的目标在特征上也应该相似
        if len(spatial_dist_matrix) > 1:
            # 提取上三角矩阵（不含对角线）
            spatial_flat = spatial_dist_matrix[np.triu_indices_from(spatial_dist_matrix, k=1)]
            feature_flat = feature_dist_matrix[np.triu_indices_from(feature_dist_matrix, k=1)]
            
            # 计算Spearman秩相关系数（更鲁棒）
            from scipy.stats import spearmanr
            if len(spatial_flat) > 2:
                correlation, _ = spearmanr(spatial_flat, feature_flat)
                spatial_context_score = -correlation  # 负相关才是好的：空间近→特征相似
            else:
                spatial_context_score = 0
    
    return {
        'foreground_background_distance': foreground_background_distance,
        'fg_bg_centroid_distance': centroid_distance,
        'silhouette_score': silhouette,
        'calinski_harabasz_score': calinski_harabasz,
        'fg_discrimination_score': fg_discrimination,
        'spatial_context_score': spatial_context_score,
        'n_foreground_samples': np.sum(fg_mask) if 'fg_mask' in locals() else 0,
        'n_background_samples': np.sum(~fg_mask) if 'fg_mask' in locals() else 0
    }


def extract_foreground_background_features(features, bboxes, image_size=(640, 480), 
                                          bg_sample_ratio=0.3):
    """
    从检测数据中提取前景（目标）和背景特征
    
    参数:
        features: 图像特征图 [C, H, W]
        bboxes: 边界框列表 [[x1, y1, x2, y2], ...]
        image_size: 图像尺寸 (W, H)
        bg_sample_ratio: 背景采样比例
    
    返回:
        前景特征和背景特征
    """
    C, H, W = features.shape
    foreground_features = []
    background_features = []
    
    # 创建目标掩码
    target_mask = np.zeros((H, W), dtype=bool)
    for bbox in bboxes:
        x1, y1, x2, y2 = bbox
        x1, x2 = int(x1 * W / image_size[0]), int(x2 * W / image_size[0])
        y1, y2 = int(y1 * H / image_size[1]), int(y2 * H / image_size[1])
        target_mask[y1:y2, x1:x2] = True
    
    # 提取前景特征（目标区域）
    foreground_indices = np.where(target_mask)
    if len(foreground_indices[0]) > 0:
        for y, x in zip(foreground_indices[0], foreground_indices[1]):
            foreground_features.append(features[:, y, x])
    
    # 采样背景特征
    background_indices = np.where(~target_mask)
    n_bg_samples = int(len(background_indices[0]) * bg_sample_ratio)
    
    if n_bg_samples > 0:
        sampled_indices = np.random.choice(
            len(background_indices[0]), 
            min(n_bg_samples, len(background_indices[0])), 
            replace=False
        )
        for idx in sampled_indices:
            y, x = background_indices[idx], background_indices[idx]
            background_features.append(features[:, y, x])
    
    return np.array(foreground_features), np.array(background_features)

def evaluate_segmentation_features(F_dense_pca, gt_segmentation, image=None, 
                                  n_segments=100, k_dimensions=20):
    """
    评估特征对分割任务的适配性
    
    参数:
        F_dense_pca: 密集特征图的PCA结果 [H, W, n_pca_components]
        gt_segmentation: 真实分割标签 [H, W]
        image: 原始图像（用于超像素分割）[H, W, 3]
        n_segments: 超像素数量
        k_dimensions: 用于评估的主成分数量
    
    返回:
        包含各项指标的字典
    """
    H, W, n_components = F_dense_pca.shape
    F_k = F_dense_pca[:, :, :min(k_dimensions, n_components)]
    
    results = {}
    
    # 1. 超像素内部一致性评估
    if image is not None:
        # 使用SLIC生成超像素
        segments = slic(image, n_segments=n_segments, compactness=10, sigma=1)
        n_segments_actual = np.max(segments) + 1
        
        intra_variances = []
        for seg_id in range(n_segments_actual):
            mask = (segments == seg_id)
            if np.sum(mask) > 1:  # 至少有两个像素
                segment_features = F_k[mask]  # [n_pixels_in_segment, k_dimensions]
                # 计算超像素内部特征方差
                variance = np.mean(np.var(segment_features, axis=0))
                intra_variances.append(variance)
        
        avg_intra_variance = np.mean(intra_variances) if intra_variances else 0
        results['avg_superpixel_variance'] = avg_intra_variance
        
        # 2. 相邻超像素边界差异性
        from skimage.segmentation import find_boundaries
        boundaries = find_boundaries(segments, mode='inner')
        
        boundary_differences = []
        for y in range(1, H-1):
            for x in range(1, W-1):
                if boundaries[y, x]:
                    # 获取当前像素及其邻居的特征
                    current_feat = F_k[y, x]
                    
                    # 检查相邻的超像素
                    neighbor_segments = set()
                    for dy in [-1, 0, 1]:
                        for dx in [-1, 0, 1]:
                            if dy == 0 and dx == 0:
                                continue
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < H and 0 <= nx < W:
                                neighbor_segments.add(segments[ny, nx])
                    
                    # 计算与相邻超像素的差异
                    for seg_id in neighbor_segments:
                        if seg_id != segments[y, x]:
                            # 找到相邻超像素的代表性特征
                            neighbor_mask = (segments == seg_id)
                            if np.sum(neighbor_mask) > 0:
                                neighbor_feat = np.mean(F_k[neighbor_mask], axis=0)
                                diff = np.linalg.norm(current_feat - neighbor_feat)
                                boundary_differences.append(diff)
        
        avg_boundary_difference = np.mean(boundary_differences) if boundary_differences else 0
        results['avg_boundary_difference'] = avg_boundary_difference
        results['boundary_contrast_ratio'] = avg_boundary_difference / (avg_intra_variance + 1e-10)
    
    # 3. 无监督聚类质量评估
    if gt_segmentation is not None:
        # 将密集特征展平
        flat_features = F_k.reshape(-1, F_k.shape[2])
        flat_labels = gt_segmentation.flatten()
        
        # 去除未标注的区域（如果有）
        valid_mask = flat_labels >= 0
        flat_features = flat_features[valid_mask]
        flat_labels = flat_labels[valid_mask]
        
        # 确定聚类数量
        n_clusters = len(np.unique(flat_labels))
        
        # 使用KMeans聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(flat_features)
        
        # 计算聚类评估指标
        ari = adjusted_rand_score(flat_labels, cluster_labels)
        nmi = normalized_mutual_info_score(flat_labels, cluster_labels)
        
        results['adjusted_rand_index'] = ari
        results['normalized_mutual_info'] = nmi
        
        # 计算聚类轮廓系数
        if len(flat_features) < 10000:  # 避免内存问题
            from sklearn.metrics import silhouette_score
            try:
                silhouette = silhouette_score(flat_features, cluster_labels)
                results['silhouette_score_clusters'] = silhouette
            except:
                results['silhouette_score_clusters'] = 0
        
        # 4. 语义边界检测能力
        # 基于特征的边缘检测
        from skimage.filters import sobel
        feature_edges = np.zeros((H, W))
        
        # 对每个特征维度计算边缘，然后合并
        for d in range(min(3, F_k.shape[2])):  # 使用前3个主成分
            channel = F_k[:, :, d]
            edges = sobel(channel)
            feature_edges += np.abs(edges)
        
        feature_edges = feature_edges / (np.max(feature_edges) + 1e-10)
        
        # 计算真实边界（从gt_segmentation）
        gt_boundaries = find_boundaries(gt_segmentation, mode='inner').astype(float)
        
        # 计算边界检测的F1分数
        if np.sum(gt_boundaries) > 0:
            # 二值化特征边缘
            threshold = np.percentile(feature_edges, 95)  # 取前5%作为边缘
            pred_boundaries = (feature_edges > threshold).astype(float)
            
            # 计算精确率、召回率、F1
            true_positives = np.sum((pred_boundaries == 1) & (gt_boundaries == 1))
            false_positives = np.sum((pred_boundaries == 1) & (gt_boundaries == 0))
            false_negatives = np.sum((pred_boundaries == 0) & (gt_boundaries == 1))
            
            precision = true_positives / (true_positives + false_positives + 1e-10)
            recall = true_positives / (true_positives + false_negatives + 1e-10)
            f1 = 2 * precision * recall / (precision + recall + 1e-10)
            
            results['boundary_precision'] = precision
            results['boundary_recall'] = recall
            results['boundary_f1_score'] = f1
    
    # 5. 特征空间的空间平滑性
    # 计算相邻像素在特征空间的平均差异
    spatial_smoothness = 0
    total_pairs = 0
    
    for y in range(H-1):
        for x in range(W-1):
            # 水平相邻
            feat1 = F_k[y, x]
            feat2 = F_k[y, x+1]
            spatial_smoothness += np.linalg.norm(feat1 - feat2)
            total_pairs += 1
            
            # 垂直相邻
            feat3 = F_k[y, x]
            feat4 = F_k[y+1, x]
            spatial_smoothness += np.linalg.norm(feat3 - feat4)
            total_pairs += 1
    
    avg_spatial_smoothness = spatial_smoothness / total_pairs if total_pairs > 0 else 0
    results['avg_spatial_smoothness'] = avg_spatial_smoothness
    
    return results


def extract_dense_features_for_segmentation(model, images, layer_name='blocks.11'):
    """
    从多模态大模型提取密集特征图（用于分割评估）
    
    参数:
        model: 预训练的多模态大模型
        images: 图像批次 [B, C, H, W]
        layer_name: 要提取特征的层名
    
    返回:
        密集特征图 [B, C_feat, H_feat, W_feat]
    """
    import torch
    import torch.nn.functional as F
    
    with torch.no_grad():
        # 获取中间层特征
        features = []
        
        def hook_fn(module, input, output):
            features.append(output)
        
        # 注册钩子
        hook = None
        for name, module in model.named_modules():
            if name == layer_name:
                hook = module.register_forward_hook(hook_fn)
                break
        
        if hook is None:
            raise ValueError(f"Layer {layer_name} not found in model")
        
        # 前向传播
        _ = model(images)
        
        # 移除钩子
        hook.remove()
        
        dense_features = features
        
        # 如果需要，将特征图插值到原始图像大小
        if dense_features.shape[2:] != images.shape[2:]:
            dense_features = F.interpolate(
                dense_features, 
                size=images.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        return dense_features.cpu().numpy()
