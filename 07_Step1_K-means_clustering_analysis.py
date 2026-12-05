import os
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    normalized_mutual_info_score,
    adjusted_rand_score,
    silhouette_score
)
from sklearn.preprocessing import StandardScaler
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from tqdm import tqdm

from utils.config import Config

# 随机初始化次数（超参数）
RANDOM_SEEDS_TIMES = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# GPU 轮廓系数安全使用的最大样本数（4090 24G，保守取 20000）
MAX_SAMPLES_FOR_GPU_SILHOUETTE = 20000


def get_cluster_num_by_folder(dataset_path: str) -> int:
    """根据子文件夹数量确定聚类数"""
    class_folders = [
        item for item in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, item))
    ]
    return len(class_folders)


def load_data(model_name: str, feature_dir: str, dataset_name: str,
              dataset_path: str, img_size: int):
    """加载特征 + 真实标签（标签仅用于评估）"""
    # 加载预提取特征
    feat_path = os.path.join(feature_dir, f"{model_name}_{dataset_name}_feat.npy")
    features = np.load(feat_path)
    if features.ndim > 2:
        features = features.reshape(features.shape[0], -1)

    # 用 ImageFolder 获取每个样本的标签
    transform = transforms.Compose([transforms.Resize((img_size, img_size))])
    dataset = ImageFolder(root=dataset_path, transform=transform)
    labels = dataset.targets

    # 特征标准化
    scaler = StandardScaler()
    features = scaler.fit_transform(features)
    return features, labels


def torch_kmeans(X: torch.Tensor, n_clusters: int, random_state: int,
                 max_iter: int = 300):
    """
    纯 GPU K‑Means，质心更新完全向量化
    X：已经在 DEVICE 上的特征张量 (n_samples, n_features)
    """
    torch.manual_seed(random_state)
    indices = torch.randperm(X.size(0))[:n_clusters]
    centroids = X[indices]

    for _ in range(max_iter):
        # 所有样本到所有质心的距离
        distances = torch.cdist(X, centroids)           # (n, k)
        labels = torch.argmin(distances, dim=1)         # (n,)

        # 向量化质心更新
        one_hot = torch.nn.functional.one_hot(labels, num_classes=n_clusters).float()  # (n, k)
        cluster_sizes = one_hot.sum(dim=0)              # (k,)
        # 处理空簇：将 size 0 的簇设为 1 避免除零，随后会用旧质心替代
        cluster_sizes = cluster_sizes.clamp(min=1)
        new_centroids = (one_hot.t() @ X) / cluster_sizes.unsqueeze(1)  # (k, d)

        empty_mask = (one_hot.sum(dim=0) == 0)
        if empty_mask.any():
            new_centroids[empty_mask] = centroids[empty_mask]

        if torch.allclose(centroids, new_centroids, atol=1e-6):
            break
        centroids = new_centroids

    return labels.cpu().numpy()


def gpu_silhouette_score(X: torch.Tensor, labels: np.ndarray) -> float:
    """
    在 GPU 上批量计算轮廓系数，速度远超 sklearn CPU 版。
    X：已经在 DEVICE 上的特征张量 (n, d)
    labels：聚类标签 (n,)
    """
    n, device = X.size(0), X.device
    labels_t = torch.tensor(labels, device=device, dtype=torch.long)

    # 全距离矩阵
    dist_mat = torch.cdist(X, X)          # (n, n)

    # ---- 计算 a_i：样本到同簇其他样本的平均距离 ----
    mask_same = (labels_t.unsqueeze(0) == labels_t.unsqueeze(1))   # (n, n)
    mask_same.fill_diagonal_(False)                                # 排除自己
    count_same = mask_same.sum(dim=1).clamp(min=1)                 # (n,)
    sum_same = (dist_mat * mask_same).sum(dim=1)                   # (n,)
    a = sum_same / count_same                                      # (n,)

    # ---- 计算 b_i：到最近其他簇的平均距离 ----
    unique_labels = torch.unique(labels_t)
    b = torch.full((n,), float('inf'), device=device)
    for ul in unique_labels:
        if (labels_t == ul).all():
            continue
        mask_other = (labels_t == ul).unsqueeze(0)                 # (n, n)
        count_other = mask_other.sum(dim=1).clamp(min=1)
        sum_other = (dist_mat * mask_other).sum(dim=1)
        avg_dist = sum_other / count_other
        # 将自身所在簇的样本置为 inf，确保只记录“其他簇”
        avg_dist[labels_t == ul] = float('inf')
        b = torch.min(b, avg_dist)

    s = (b - a) / torch.max(a, b)           # (n,)

    # 单样本簇按 sklearn 规范设为 0
    cluster_counts = torch.bincount(labels_t[labels_t >= 0],
                                    minlength=len(unique_labels))
    single_labels = unique_labels[cluster_counts == 1]
    if len(single_labels) > 0:
        single_mask = (labels_t.unsqueeze(1) == single_labels.unsqueeze(0)).any(dim=1)
        s[single_mask] = 0.0

    s = torch.clamp(s, -1.0, 1.0)
    return s.mean().item()


def compute_metrics(features: np.ndarray, labels: np.ndarray,
                    n_clusters: int, random_state: int,
                    X_gpu: torch.Tensor) -> tuple:
    """
    聚类 + 指标计算。X_gpu 是已经放在 DEVICE 的特征张量，避免重复转移。
    """
    # 1. GPU K‑Means
    pred_labels = torch_kmeans(X_gpu, n_clusters, random_state)

    # 2. NMI / ARI（仍在 CPU，但只涉及标签，开销极小）
    nmi = normalized_mutual_info_score(labels, pred_labels)
    ari = adjusted_rand_score(labels, pred_labels)

    # 3. 轮廓系数：优先用 GPU，样本太多则退化为 sklearn 随机子集
    n_samples = X_gpu.size(0)
    if n_samples <= MAX_SAMPLES_FOR_GPU_SILHOUETTE:
        sil = gpu_silhouette_score(X_gpu, pred_labels)
    else:
        # sklearn 的 sample_size 会随机采样子集，大大加快速度
        sil = silhouette_score(features, pred_labels,
                               sample_size=MAX_SAMPLES_FOR_GPU_SILHOUETTE,
                               random_state=random_state)
    return nmi, ari, sil


def run_experiment(model_name: str, feature_dir: str, dataset_name: str,
                   dataset_dir: str, pbar: tqdm, img_size: int):
    """多随机种子实验，返回均值±标准差"""
    dataset_path = os.path.join(dataset_dir, dataset_name)
    features, labels = load_data(model_name, feature_dir, dataset_name,
                                 dataset_path, img_size)
    n_clusters = get_cluster_num_by_folder(dataset_path)

    # ========= 关键优化：特征只需一次上传到 GPU =========
    X_gpu = torch.tensor(features, dtype=torch.float32, device=DEVICE)

    nmi_list, ari_list, sil_list = [], [], []
    for seed in tqdm(range(RANDOM_SEEDS_TIMES),
                     desc=f"📌 {model_name} | {dataset_name}",
                     leave=False):
        nmi, ari, sil = compute_metrics(features, labels, n_clusters, seed, X_gpu)
        nmi_list.append(nmi)
        ari_list.append(ari)
        sil_list.append(sil)
# 每个种子让主进度条前进 1 步（整数步进）
        if pbar:
            pbar.update(1)

    return {
        "n_clusters": n_clusters,
        "nmi_mean": round(np.mean(nmi_list), 4),
        "nmi_std": round(np.std(nmi_list), 4),
        "ari_mean": round(np.mean(ari_list), 4),
        "ari_std": round(np.std(ari_list), 4),
        "sil_mean": round(np.mean(sil_list), 4),
        "sil_std": round(np.std(sil_list), 4),
    }


if __name__ == "__main__":
    config = Config()
    FEATURE_DIR = config.vfm_feature_cache_dir_cls
    DATASET_ROOT = config.DATASET_DIR
    MODEL_NAMES = config.VFM_MODELS
    DATASET_NAMES = config.CLS_IMAGE_NAMES
    IMG_SIZE = config.IMAGE_SIZE                              # 在整个 main 内可见

    results = []
    total_tasks = len(MODEL_NAMES) * len(DATASET_NAMES) * RANDOM_SEEDS_TIMES
    main_pbar = tqdm(total=total_tasks, desc="📊 整体聚类进度", unit="step")

    print("=" * 80)
    print("🚀 聚类分析启动 | 聚类数 = 数据集类别文件夹数量 | 全 GPU 加速")
    print("=" * 80)

    for model in MODEL_NAMES:
        for data_name in DATASET_NAMES:
            try:
                res = run_experiment(model, FEATURE_DIR, data_name,
                                     DATASET_ROOT, main_pbar, IMG_SIZE)
                results.append({
                    "Model": model,
                    "Dataset": data_name,
                    "Cluster_Num": res["n_clusters"],
                    "NMI(mean±std)": f"{res['nmi_mean']}±{res['nmi_std']}",
                    "ARI(mean±std)": f"{res['ari_mean']}±{res['ari_std']}",
                    "Silhouette(mean±std)": f"{res['sil_mean']}±{res['sil_std']}"
                })
                tqdm.write(
                    f"✅ {model} | {data_name} | 聚类数: {res['n_clusters']}")
            except Exception as e:
                tqdm.write(f"❌ {model} | {data_name} | 失败: {str(e)}")
                main_pbar.update(RANDOM_SEEDS_TIMES)

    main_pbar.close()

    result_dir = config.RESULT_DIR + "./results/07_Step1_K-means_clustering_analysis/"
    os.makedirs(result_dir, exist_ok=True)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(result_dir, "clustering_metrics_results.csv"),
              index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("✅ 全部完成！结果已保存至: clustering_metrics_results.csv")
    print("=" * 80)

    # 对表格就结果进行优化
    # 1. 读取数据
# 读取聚类指标结果
    file_path = os.path.join(result_dir, "clustering_metrics_results.csv")
    df = pd.read_csv(file_path)

    # 创建一个空列表来存储新的列结构
    new_columns = []

    # 方法：直接构造 MultiIndex 并重塑
    # 首先，我们把 Model 设为索引
    df.set_index('Model', inplace=True)

    # 准备要保留的列
    metrics = ['Cluster_Num', 'NMI(mean±std)', 'ARI(mean±std)', 'Silhouette(mean±std)']
    datasets = df['Dataset'].unique()

    # 使用 pivot_table 进行重塑
    # index: Model
    # columns: Dataset (作为第一层), Metric (作为第二层)
    # values: 对应的数值

# 先将数据 melt 为长格式，再 pivot 为宽格式
    df_melted = df.reset_index()
    df_melted = df_melted.melt(id_vars=['Model', 'Dataset'],
                               value_vars=metrics,
                               var_name='Metric',
                               value_name='Value')

    # 创建透视表
    # 列索引将是 MultiIndex: (Dataset, Metric)
    pivot_df = df_melted.pivot_table(index='Model',
                                     columns=['Dataset', 'Metric'],
                                     values='Value',
                                     aggfunc='first')  # 假设没有重复项

    # 重新索引列，确保顺序是 Dataset1: [Num, NMI, ARI, Silhouette], Dataset2: [...]
    # 获取当前的列索引
    current_cols = pivot_df.columns

    # 4. 输出结果
    print("处理后的数据预览：")
    print(pivot_df)

    # 5. 保存到新文件
    output_file = 'restructured_clustering_results.csv'
    # 注意：保存时，列索引是多级的，pandas 默认会将多级列名写入
    pivot_df.to_csv(os.path.join(result_dir, output_file), encoding='utf-8-sig')  # utf-8-sig 防止中文乱码
    print(f"\n结果已保存至: {output_file}")