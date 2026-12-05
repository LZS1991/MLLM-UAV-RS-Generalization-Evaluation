import numpy as np
import pandas as pd
from scipy.spatial import KDTree

def calculate_evaluation_metrics(features, grid_coordinates=None):
    """
    计算多模态大模型特征提取能力的四个评估指标
    
    参数:
    features: [N, 3] 的特征矩阵，其中N是图像区域数
    grid_coordinates: 可选，每个特征点的网格坐标 [N, 2] (行, 列)
    
    返回:
    dict: 包含四个评估指标的字典
    """
    # 1. 信息保真度与强度（总方差）
    total_variance = np.sum(np.var(features, axis=0))
    
    # 2. 特征空间规整性与判别潜力
    # 计算平均最近邻距离
    tree = KDTree(features)
    distances, _ = tree.query(features, k=2)  # k=2 包含自身，取第二个最近邻
    avg_nearest_neighbor_distance = np.mean(distances[:, 1])
    
    # 计算特征分布半径
    centroid = np.mean(features, axis=0)
    radii = np.linalg.norm(features - centroid, axis=1)
    avg_radius = np.mean(radii)
    radius_std = np.std(radii)
    
    # 3. 特征各向同性（信息均衡度，方差熵）
    variances = np.var(features, axis=0)
    p = variances / np.sum(variances)  # 归一化为概率分布
    entropy = -np.sum(p * np.log(p + 1e-10))  # 加1e-10避免log(0)
    
    # 4. 空间一致性（局部平滑性）
    if grid_coordinates is not None:
        # 初始化相似度列表
        local_similarities = []
        
        # 遍历每个特征点
        for i in range(features.shape[0]):
            # 获取当前点的网格坐标
            row, col = grid_coordinates[i]
            
            # 找到4邻域点的索引
            neighbor_indices = []
            # 上
            if row > 0:
                idx = np.where((grid_coordinates[:, 0] == row-1) & (grid_coordinates[:, 1] == col))
                if len(idx[0]) > 0:
                    neighbor_indices.append(idx[0][0])
            # 下
            if row < grid_coordinates[:, 0].max():
                idx = np.where((grid_coordinates[:, 0] == row+1) & (grid_coordinates[:, 1] == col))
                if len(idx[0]) > 0:
                    neighbor_indices.append(idx[0][0])
            # 左
            if col > 0:
                idx = np.where((grid_coordinates[:, 0] == row) & (grid_coordinates[:, 1] == col-1))
                if len(idx[0]) > 0:
                    neighbor_indices.append(idx[0][0])
            # 右
            if col < grid_coordinates[:, 1].max():
                idx = np.where((grid_coordinates[:, 0] == row) & (grid_coordinates[:, 1] == col+1))
                if len(idx[0]) > 0:
                    neighbor_indices.append(idx[0][0])
            
            # 计算当前点与邻域点的平均余弦相似度
            if neighbor_indices:
                current_feature = features[i]
                neighbor_features = features[neighbor_indices]
                
                # 归一化特征向量
                current_norm = current_feature / np.linalg.norm(current_feature)
                neighbor_norm = neighbor_features / np.linalg.norm(neighbor_features, axis=1, keepdims=True)
                
                # 计算余弦相似度
                similarities = np.dot(neighbor_norm, current_norm)
                local_similarities.append(np.mean(similarities))
        
        # 如果有邻域点，计算全局平均相似度
        if local_similarities:
            avg_local_similarity = np.mean(local_similarities)
        else:
            avg_local_similarity = 0.0
    else:
        avg_local_similarity = None
    
    # 返回所有指标
    return {
        'total_variance': total_variance,  # 信息强度
        'avg_nearest_neighbor_distance': avg_nearest_neighbor_distance,  # 空间规整性
        'avg_radius': avg_radius,  # 分布集中度
        'radius_std': radius_std,  # 分布集中度
        'entropy': entropy,  # 信息均衡度
        'avg_local_similarity': avg_local_similarity  # 局部平滑性
    }
    
def print_evaluation_metrics(metrics):
    # 打印结果
    print("评估指标结果:")
    print(f"信息强度 (总方差): {metrics['total_variance']:.2f}")
    print(f"空间规整性 (平均最近邻距离): {metrics['avg_nearest_neighbor_distance']:.4f}")
    print(f"分布集中度 (平均半径): {metrics['avg_radius']:.2f}")
    print(f"分布集中度 (半径标准差): {metrics['radius_std']:.2f}")
    print(f"信息均衡度 (方差熵): {metrics['entropy']:.2f}")
    print(f"局部平滑性 (平均邻域相似度): {metrics['avg_local_similarity']:.2f}")
    
def compare_evaluation_metrics(model_names, image_types = None, image_names=None, metricses=None):
    information_intensity = [metrics['total_variance'] for metrics in metricses]
    space_regularity = [metrics['avg_nearest_neighbor_distance'] for metrics in metricses]
    distribution_centrality_average_radius = [metrics['avg_radius'] for metrics in metricses]
    distribution_centrality_radius_std = [metrics['radius_std'] for metrics in metricses]
    information_balance = [metrics['entropy'] for metrics in metricses]
    local_smoothness = [metrics['avg_local_similarity'] for metrics in metricses]
    retults = pd.DataFrame({
        '模型名称': model_names,
        '图像类型': image_types,
        '图像名称': image_names,
        '信息强度(总方差)': information_intensity,
        '空间规整性(平均最近邻距离)': space_regularity,
        '分布集中度(平均半径)': distribution_centrality_average_radius,
        '分布集中度(半径标准差)': distribution_centrality_radius_std,
        '信息均衡度': information_balance,
        '局部平滑性': local_smoothness
    })
    
    return retults

def calclate_evaluation_mean_metrics(metricses):
    total_variance = np.mean([metrics['total_variance'] for metrics in metricses])
    avg_nearest_neighbor_distance = np.mean([metrics['avg_nearest_neighbor_distance'] for metrics in metricses])
    avg_radius = np.mean([metrics['avg_radius'] for metrics in metricses])
    radius_std = np.mean([metrics['radius_std'] for metrics in metricses])
    entropy = np.mean([metrics['entropy'] for metrics in metricses])
    avg_local_similarity = np.mean([metrics['avg_local_similarity'] for metrics in metricses if metrics['avg_local_similarity'] is not None])
    
    return {
        'total_variance': total_variance,
        'avg_nearest_neighbor_distance': avg_nearest_neighbor_distance,
        'avg_radius': avg_radius,
        'radius_std': radius_std,
        'entropy': entropy,
        'avg_local_similarity': avg_local_similarity
    }
    