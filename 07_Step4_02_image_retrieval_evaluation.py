import os
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
from numba import njit

from utils.config import Config


# ===================== AP 的 Numba 实现 =====================
@njit
def average_precision_score_numba(y_true, y_score):
    """
    与 sklearn.metrics.average_precision_score 计算逻辑完全一致。
    y_true: 0/1 标签数组
    y_score: 预测分数数组（越高越相关）
    """
    # 按分数降序排序
    order = np.argsort(-y_score)
    y_true = y_true[order]
    y_score = y_score[order]

    # 累积真阳性
    tp = np.cumsum(y_true)
    fp = np.cumsum(1 - y_true)

    # 查准率
    prec = tp / (tp + fp + 1e-16)
    # 查全率
    recall = tp / (tp[-1] + 1e-16)

    # 计算 AP（梯形积分）
    ap = 0.0
    prev_recall = 0.0
    for i in range(len(recall)):
        if recall[i] > prev_recall:
            ap += prec[i] * (recall[i] - prev_recall)
            prev_recall = recall[i]
    return ap


@njit(parallel=True)
def compute_ap_batch(sorted_indices, gallery_labels, sim, query_labels):
    """
    批量计算一个 batch 中所有查询的 AP。
    sorted_indices: (B, N_g) 每行是相似度降序的索引
    gallery_labels: (N_g,)
    sim: (B, N_g) 相似度矩阵（未排序的原始分数）
    query_labels: (B,)
    返回 ap_list: list of float
    """
    B = sorted_indices.shape[0]
    ap_list = np.zeros(B)
    for i in range(B):
        idx = sorted_indices[i]
        match = (gallery_labels[idx] == query_labels[i]).astype(np.int32)
        # 注意：sim[i] 必须按照相同的 idx 顺序取出分数
        scores = sim[i, idx]
        ap_list[i] = average_precision_score_numba(match, scores)
    return ap_list


# ===================== 特征加载（不变） =====================
def load_features(feature_root, dataset_name, model_name, split="train_data"):
    split_path = os.path.join(feature_root, dataset_name, model_name, split)
    if not os.path.exists(split_path):
        raise ValueError(f"特征路径不存在: {split_path}")

    class_names = sorted([f.split(".npy")[0] for f in os.listdir(split_path) if f.endswith(".npy")])
    all_features = []
    all_labels = []

    for cls_idx, cls_name in enumerate(class_names):
        cls_path = os.path.join(split_path, f"{cls_name}.npy")
        cls_feat = np.load(cls_path)
        all_features.append(cls_feat)
        all_labels.append(np.ones(len(cls_feat)) * cls_idx)

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0).astype(int)
    return features, labels, class_names


# ===================== 优化后的检索指标计算 =====================
def compute_retrieval_metrics(query_feats, query_labels, gallery_feats, gallery_labels, batch_size=128):
    # 1. 归一化
    query_feats = query_feats / (np.linalg.norm(query_feats, axis=1, keepdims=True) + 1e-12)
    gallery_feats = gallery_feats / (np.linalg.norm(gallery_feats, axis=1, keepdims=True) + 1e-12)

    num_queries = query_feats.shape[0]
    gallery_labels = np.asarray(gallery_labels)

    # 累积量
    correct_at_1 = 0
    correct_at_5 = 0
    correct_at_10 = 0
    ap_list = []

    # 2. 分批处理查询集
    for start in tqdm(range(0, num_queries, batch_size), desc="计算检索指标"):
        end = min(start + batch_size, num_queries)
        batch_q_feats = query_feats[start:end]
        batch_q_labels = query_labels[start:end]

        # 相似度矩阵 (B, N_g)
        sim = np.dot(batch_q_feats, gallery_feats.T)

        # 排序索引 (B, N_g)
        sorted_indices = np.argsort(-sim, axis=1)

        # ---- 向量化 Recall@k ----
        top_k_1 = sorted_indices[:, :1]
        top_k_5 = sorted_indices[:, :5]
        top_k_10 = sorted_indices[:, :10]

        # 取出对应标签 (B, k) 并与查询标签比较
        match_1 = (gallery_labels[top_k_1] == batch_q_labels[:, None]).any(axis=1)
        match_5 = (gallery_labels[top_k_5] == batch_q_labels[:, None]).any(axis=1)
        match_10 = (gallery_labels[top_k_10] == batch_q_labels[:, None]).any(axis=1)

        correct_at_1 += match_1.sum()
        correct_at_5 += match_5.sum()
        correct_at_10 += match_10.sum()

        # ---- 批量 AP 计算（Numba） ----
        batch_ap = compute_ap_batch(sorted_indices, gallery_labels, sim, batch_q_labels)
        ap_list.extend(batch_ap.tolist())

    recall_1 = correct_at_1 / num_queries
    recall_5 = correct_at_5 / num_queries
    recall_10 = correct_at_10 / num_queries
    mAP = np.mean(ap_list)

    return {
        "Recall@1": recall_1,
        "Recall@5": recall_5,
        "Recall@10": recall_10,
        "mAP": mAP
    }


# ===================== 并行化数据集/模型评估 =====================
def evaluate_one(dataset, model, feature_root):
    """单个 (数据集, 模型) 的评估，供并行调用"""
    try:
        gallery_feats, gallery_labels, _ = load_features(feature_root, dataset, model, "train_data")
        query_feats, query_labels, _ = load_features(feature_root, dataset, model, "val_data")
    except Exception as e:
        print(f"加载特征失败 [{dataset}/{model}]: {e}")
        return dataset, model, None

    metrics = compute_retrieval_metrics(query_feats, query_labels, gallery_feats, gallery_labels)

    print(f"\n===== {dataset} - {model} =====")
    print(f"Recall@1: {metrics['Recall@1']:.4f}")
    print(f"Recall@5: {metrics['Recall@5']:.4f}")
    print(f"Recall@10: {metrics['Recall@10']:.4f}")
    print(f"mAP: {metrics['mAP']:.4f}")

    return dataset, model, metrics


def evaluate_retrieval(feature_root, dataset_names, model_names, n_jobs=-1):
    """
    批量评估，n_jobs 控制并行进程数 (-1 表示使用所有 CPU)
    """
    # 生成所有任务
    tasks = [(ds, md) for ds in dataset_names for md in model_names]

    # 并行计算
    results = Parallel(n_jobs=n_jobs)(
        delayed(evaluate_one)(ds, md, feature_root) for ds, md in tqdm(tasks, desc="整体进度")
    )

    # 重新组织为字典
    all_results = {}
    for ds, md, metrics in results:
        all_results.setdefault(ds, {})[md] = metrics

    return all_results


# ===================== 结果保存（不变） =====================
def save_results(all_results, save_path):
    import pandas as pd

    rows = []
    for dataset, model_metrics in all_results.items():
        for model, metrics in model_metrics.items():
            if metrics is None:
                row = [dataset, model, np.nan, np.nan, np.nan, np.nan]
            else:
                row = [
                    dataset, model,
                    metrics["Recall@1"],
                    metrics["Recall@5"],
                    metrics["Recall@10"],
                    metrics["mAP"]
                ]
            rows.append(row)

    df = pd.DataFrame(
        rows,
        columns=["Dataset", "Model", "Recall@1", "Recall@5", "Recall@10", "mAP"]
    )
    df.to_csv(save_path, index=False, float_format="%.4f")
    print(f"\n结果已保存至: {save_path}")


# ===================== 主执行流程 =====================
if __name__ == "__main__":
    config = Config()
    FEATURE_ROOT = config.vfm_feature_cache_dir_det
    DATASET_NAMES = config.DET_CROP_IMAGE_NAMES
    MODEL_NAMES = list(config.VFM_MODELS.keys())   # 确保可迭代
    RESULT_FILE = "results/07_Step4_02_image_retrieval_evaluation/retrieval_evaluation_results.csv"
    RESULT_PATH = os.path.join(config.RESULT_DIR, RESULT_FILE)
    os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)

    # 执行评估（自动多进程）
    results = evaluate_retrieval(FEATURE_ROOT, DATASET_NAMES, MODEL_NAMES, n_jobs=8)

    # 保存结果
    save_results(results, RESULT_PATH)