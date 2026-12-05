import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import normalize
from torchvision.datasets import ImageFolder
import torchvision.transforms as transforms
from tqdm import tqdm

from utils.config import Config

# ---------- 超参数 ----------
K_VALUES = [1, 5, 10, 20]  # 待评估的 k 值
TEMPERATURE = 0.07  # 温度缩放系数
N_SPLITS = 5  # 不同 train/test 划分的重复次数
TEST_SIZE = 0.3  # 测试集占比
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 为了在 GPU 上批量处理测试样本，避免显存溢出，设置最大测试批次大小
MAX_TEST_BATCH = 8192


def load_features_and_labels(model_name, feature_dir, dataset_name,
                             dataset_path, img_size):
    """
    加载预提取特征（.npy）和真实标签（通过 ImageFolder 获取）
    特征会进行 L2 归一化，以满足余弦距离计算的要求。
    """
    feat_path = os.path.join(feature_dir, f"{model_name}_{dataset_name}_feat.npy")
    features = np.load(feat_path)
    if features.ndim > 2:
        features = features.reshape(features.shape[0], -1)

    # 获取标签（样本顺序与特征文件一致）
    transform = transforms.Compose([transforms.Resize((img_size, img_size))])
    dataset = ImageFolder(root=dataset_path, transform=transform)
    labels = np.array(dataset.targets)

    # L2 归一化，确保余弦距离等效于点积
    features = normalize(features, norm='l2', axis=1)
    return features, labels


def knn_classify(train_feats, train_labels, test_feats, k, temperature):
    """
    对单批测试样本进行 k-NN 预测。

    参数:
        train_feats: (N_train, D) 训练集特征，已 L2 归一化
        train_labels: (N_train,) 训练集标签
        test_feats: (N_test, D) 测试集特征，已 L2 归一化
        k: 近邻数
        temperature: 温度系数

    返回:
        pred_labels: (N_test,) 预测类别
        top5_indices: (N_test, 5) Top‑5 类别索引
    """
    # 计算余弦相似度（已归一化，点积即为余弦相似度）
    sim = torch.mm(test_feats, train_feats.t())  # (N_test, N_train)

    # 取出 top‑k 相似度及索引
    topk_sim, topk_indices = sim.topk(k, dim=1)  # (N_test, k)

    # 权重 = exp(sim / temperature)
    weights = torch.exp(topk_sim / temperature)  # (N_test, k)

    # 将训练标签转为 one‑hot 以便加权投票
    num_classes = train_labels.max().item() + 1
    train_labels_onehot = torch.zeros(train_labels.size(0), num_classes,
                                      device=DEVICE)
    train_labels_onehot.scatter_(1, train_labels.unsqueeze(1), 1)

    # 加权投票：对每个测试样本，取出对应的 k 个邻居的 one‑hot 并加权求和
    votes = torch.bmm(weights.unsqueeze(1),
                      train_labels_onehot[topk_indices]).squeeze(1)  # (N_test, num_classes)

    pred_labels = votes.argmax(dim=1)
    top5_indices = votes.topk(min(5, num_classes), dim=1).indices
    return pred_labels, top5_indices


def evaluate_one_split(train_feats, train_labels, test_feats, test_labels):
    """
    在一个固定划分上评估所有 k 值。
    返回:
        results: dict, key = k, value = (top1_acc, top5_acc, per_class_acc_dict)
    """
    # 转换为 GPU 张量
    train_feats_t = torch.tensor(train_feats, dtype=torch.float32, device=DEVICE)
    train_labels_t = torch.tensor(train_labels, dtype=torch.long, device=DEVICE)
    test_feats_t = torch.tensor(test_feats, dtype=torch.float32, device=DEVICE)
    test_labels_t = torch.tensor(test_labels, dtype=torch.long, device=DEVICE)

    results_for_k = {}
    for k in K_VALUES:
        all_preds = []
        all_top5 = []
        # 分批处理测试样本，防止显存溢出
        n_test = test_feats_t.size(0)
        for start in range(0, n_test, MAX_TEST_BATCH):
            end = min(start + MAX_TEST_BATCH, n_test)
            batch_feats = test_feats_t[start:end]
            preds, top5 = knn_classify(train_feats_t, train_labels_t,
                                       batch_feats, k, TEMPERATURE)
            all_preds.append(preds)
            all_top5.append(top5)

        pred_labels = torch.cat(all_preds, dim=0)
        top5_indices = torch.cat(all_top5, dim=0)

        # 计算 Top‑1 准确率
        correct = (pred_labels == test_labels_t).float()
        top1_acc = correct.mean().item() * 100

        # 计算 Top‑5 准确率
        # 正确标签在 top‑5 内
        correct_top5 = top5_indices.eq(test_labels_t.unsqueeze(1)).any(dim=1).float()
        top5_acc = correct_top5.mean().item() * 100

        # 计算每个类别的准确率
        per_class_acc = {}
        for cls in torch.unique(test_labels_t):
            cls_mask = (test_labels_t == cls)
            cls_correct = correct[cls_mask].sum().item()
            cls_total = cls_mask.sum().item()
            per_class_acc[cls.item()] = cls_correct / cls_total * 100 if cls_total > 0 else 0.0

        results_for_k[k] = (top1_acc, top5_acc, per_class_acc)
    return results_for_k


def run_knn_experiment(model_name, feature_dir, dataset_name,
                       dataset_dir, img_size, pbar):
    """对一个模型-数据集组合进行多次划分的 k‑NN 评估"""
    dataset_path = os.path.join(dataset_dir, dataset_name)
    features, labels = load_features_and_labels(model_name, feature_dir,
                                                dataset_name, dataset_path, img_size)

    # 用于记录所有 split 的结果，结构：{k: {metric: [val1, val2, ...]}}
    accum = {k: {"top1": [], "top5": [], "per_class": []} for k in K_VALUES}

    # StratifiedShuffleSplit 进行分层划分
    sss = StratifiedShuffleSplit(n_splits=N_SPLITS, test_size=TEST_SIZE,
                                 random_state=42)  # 固定总种子，每次 split 会递增
    for split_idx, (train_idx, test_idx) in enumerate(sss.split(features, labels)):
        train_feats = features[train_idx]
        train_labels = labels[train_idx]
        test_feats = features[test_idx]
        test_labels = labels[test_idx]

        res = evaluate_one_split(train_feats, train_labels,
                                 test_feats, test_labels)

        for k, (top1, top5, per_class) in res.items():
            accum[k]["top1"].append(top1)
            accum[k]["top5"].append(top5)
            accum[k]["per_class"].append(per_class)

        # 更新主进度条（每个 split 算一步）
        if pbar:
            pbar.update(1)

    # 汇总均值±标准差
    summary = []
    for k in K_VALUES:
        top1_vals = accum[k]["top1"]
        top5_vals = accum[k]["top5"]
        mean_top1 = np.mean(top1_vals)
        std_top1 = np.std(top1_vals, ddof=1) if len(top1_vals) > 1 else 0.0
        mean_top5 = np.mean(top5_vals)
        std_top5 = np.std(top5_vals, ddof=1) if len(top5_vals) > 1 else 0.0

        # 各分类准确率在多次 split 间的平均值（每个类别取各 split 的均值）
        # 先收集所有出现过的类别
        all_classes = set()
        for per_class_dict in accum[k]["per_class"]:
            all_classes.update(per_class_dict.keys())
        mean_per_class = {}
        for cls in sorted(all_classes):
            vals = [d.get(cls, 0.0) for d in accum[k]["per_class"]]
            mean_per_class[cls] = np.mean(vals)

        summary.append({
            "Model": model_name,
            "Dataset": dataset_name,
            "k": k,
            "Top1_mean": round(mean_top1, 2),
            "Top1_std": round(std_top1, 2),
            "Top5_mean": round(mean_top5, 2),
            "Top5_std": round(std_top5, 2),
            "Per_class_accuracy_mean": mean_per_class  # 字典，后续保存时会展开
        })

    return summary


if __name__ == "__main__":
    config = Config()
    FEATURE_DIR = config.vfm_feature_cache_dir_cls
    DATASET_ROOT = config.DATASET_DIR
    MODEL_NAMES = config.VFM_MODELS
    # 仅使用场景分类数据集（k‑NN 需要类别标签）
    DATASET_NAMES = config.CLS_IMAGE_NAMES  # 例如 ["AID", "UCMerced", "MLRSNet", ...]
    IMG_SIZE = 224

    # 总任务数：每个模型-数据集组合执行 N_SPLITS 次评估
    total_tasks = len(MODEL_NAMES) * len(DATASET_NAMES) * N_SPLITS
    main_pbar = tqdm(total=total_tasks, desc="🔍 k‑NN 评估进度", unit="split")

    print("=" * 80)
    print("🔬 启动 k‑NN 非参数特征可判别性评估")
    print(f"k 取值: {K_VALUES} | 温度系数: {TEMPERATURE} | 重复划分: {N_SPLITS} 次")
    print("=" * 80)

    all_results = []

    for model in MODEL_NAMES:
        for data_name in DATASET_NAMES:
            try:
                summary = run_knn_experiment(model, FEATURE_DIR, data_name,
                                             DATASET_ROOT, IMG_SIZE, main_pbar)
                all_results.extend(summary)
                tqdm.write(f"✅ {model} | {data_name} | "
                           f"k=1  top1={summary[0]['Top1_mean']:.2f}% | "
                           f"k=5  top1={summary[1]['Top1_mean']:.2f}% | "
                           f"k=10  top1={summary[2]['Top1_mean']:.2f}% | "
                           f"k=20  top1={summary[3]['Top1_mean']:.2f}% | "
                           )
            except Exception as e:
                tqdm.write(f"❌ {model} | {data_name} | 失败: {str(e)}")
                main_pbar.update(N_SPLITS)

    main_pbar.close()

    # ---------- 保存结果 ----------
    result_dir = os.path.join(config.RESULT_DIR, "results/07_Step2_K-NN_non_parametric_feature_discriminability_evaluation")
    os.makedirs(result_dir, exist_ok=True)

    # 1. 汇总表（每个模型-数据集-k 一行，per_class 单独保存）
    summary_df = pd.DataFrame(all_results)
    # 将 Per_class_accuracy_mean 字典展开为字符串，便于直接查看
    summary_df["Per_class_str"] = summary_df["Per_class_accuracy_mean"].apply(
        lambda d: "; ".join(f"{c}:{v:.1f}" for c, v in d.items())
    )
    # 去掉原始字典列，保存为 CSV
    output_cols = ["Model", "Dataset", "k", "Top1_mean", "Top1_std",
                   "Top5_mean", "Top5_std", "Per_class_str"]
    summary_df[output_cols].to_csv(
        os.path.join(result_dir, "kNN_metrics_summary.csv"),
        index=False, encoding="utf-8-sig"
    )

    # 2. 同时保存详细的每类准确率数据（便于后续分析）
    per_class_data = []
    for row in all_results:
        for cls, acc in row["Per_class_accuracy_mean"].items():
            per_class_data.append({
                "Model": row["Model"],
                "Dataset": row["Dataset"],
                "k": row["k"],
                "Class": cls,
                "Accuracy": acc
            })
    per_class_df = pd.DataFrame(per_class_data)
    per_class_df.to_csv(
        os.path.join(result_dir, "kNN_per_class_accuracy.csv"),
        index=False, encoding="utf-8-sig"
    )

    print("\n" + "=" * 80)
    print("✅ k‑NN 评估全部完成！")
    print(f"汇总结果: {os.path.join(result_dir, '07_Step2_kNN_metrics_summary.csv')}")
    print(f"类别明细: {os.path.join(result_dir, '07_Step2_kNN_per_class_accuracy.csv')}")
    print("=" * 80)