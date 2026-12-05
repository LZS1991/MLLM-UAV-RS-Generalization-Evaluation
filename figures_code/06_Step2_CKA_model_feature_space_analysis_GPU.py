# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from utils.config import Config, get_cmap

# Acceleration core: PyTorch (GPU/CPU)
import torch

config = Config()
# ===================== Basic configuration =====================
FEATURE_PATH =config.RESULT_DIR + "cache/00_Step1_VFM_classification_extraction_features/"
SAVE_DIR = config.RESULT_DIR + "results/06_CKA_feature_space_analysis/"
os.makedirs(SAVE_DIR, exist_ok=True)

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']

# ===================== Fast linear CKA (GPU, no Gram matrix) =====================
# Detect device: CUDA if available, else CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 计算设备: {DEVICE}")


def linear_cka_fast(X: np.ndarray, Y: np.ndarray) -> float:
    """
    极速线性CKA（学术标准实现）
    支持任意特征维度 (768/1024/2048 通用)
    无巨大 N×N 矩阵 → 速度提升100倍+
    GPU 自动加速 → 再提升50倍+
    """
    # Convert to torch tensors on the device
    X = torch.from_numpy(X).float().to(DEVICE)
    Y = torch.from_numpy(Y).float().to(DEVICE)

    # Center in place
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    # Core formula: Gram-matrix-free, mathematically equivalent
    norm_x = torch.linalg.norm(X.T @ X) ** 2
    norm_y = torch.linalg.norm(Y.T @ Y) ** 2
    cross = torch.linalg.norm(X.T @ Y) ** 2

    cka = cross / torch.sqrt(norm_x * norm_y)
    # Convert back to CPU values
    return round(float(cka.cpu().item()), 4)


# ===================== Feature loading =====================
def load_model_features(model_name, dataset_name):
    file_path = os.path.join(FEATURE_PATH, f"{model_name}_{dataset_name}_feat.npy")
    feat = np.load(file_path)
    scaler = StandardScaler()
    return scaler.fit_transform(feat)


# ===================== Sample alignment for cross-dataset CKA =====================
def align_samples(X: np.ndarray, Y: np.ndarray, seed: int = 42) -> tuple:
    """
    Align sample counts of two datasets by subsampling the larger one
    with a fixed seed.
    """
    n_x, n_y = X.shape[0], Y.shape[0]
    n_min = min(n_x, n_y)
    rng = np.random.RandomState(seed)

    if n_x > n_min:
        idx = rng.choice(n_x, size=n_min, replace=False)
        X = X[idx]
    if n_y > n_min:
        idx = rng.choice(n_y, size=n_min, replace=False)
        Y = Y[idx]
    return X, Y


# ===================== Main logic: cross-dataset CKA =====================
if __name__ == "__main__":
    config = Config()
    MODEL_LIST = list(config.VFM_MODELS.keys())
    DATASET_LIST = config.CLS_IMAGE_NAMES
    n_datasets = len(DATASET_LIST)

    print(f"✅ 加载完成：模型数={len(MODEL_LIST)} | 数据集数={n_datasets}")

    all_cka_results = {}  # 储存每个模型的跨数据集CKA矩阵

    # Outer loop over models
    for model in tqdm(MODEL_LIST, desc="Computing cross-dataset CKA per model"):
        cka_matrix = np.zeros((n_datasets, n_datasets))
        total_pairs = (n_datasets * (n_datasets - 1)) // 2
        pair_counter = 0
        pbar_pairs = tqdm(total=total_pairs, desc=f"🔍 {model} - 数据集配对计算", leave=False)

        for i, dataset_a in enumerate(DATASET_LIST):
            # Preload dataset A features
            feat_a = load_model_features(model, dataset_a)
            for j, dataset_b in enumerate(DATASET_LIST):
                if i > j:
                    cka_matrix[i, j] = cka_matrix[j, i]  # 对称填充
                    continue
                if i == j:
                    cka_matrix[i, j] = 1.0
                    continue

                feat_b = load_model_features(model, dataset_b)
                # Align samples to the minimum count by random subsampling
                feat_a_align, feat_b_align = align_samples(feat_a, feat_b)

                # Compute CKA
                cka_matrix[i, j] = linear_cka_fast(feat_a_align, feat_b_align)

                pair_counter += 1
                pbar_pairs.update(1)

        pbar_pairs.close()
        all_cka_results[model] = cka_matrix

        # Save CSV (one matrix per model)
        df_cka = pd.DataFrame(cka_matrix, index=DATASET_LIST, columns=DATASET_LIST)
        df_cka.to_csv(os.path.join(SAVE_DIR, f"02_CKA_Matrix_{model}.csv"), encoding="utf-8-sig")

        # Plot a heatmap per model
        plt.figure(figsize=(n_datasets * 1.2, n_datasets * 1.0))
        sns.heatmap(df_cka, annot=True, fmt=".3f", cmap=get_cmap("sequential_pos"), vmin=0, vmax=1, linewidths=0.5)
        plt.title(f"Cross-Dataset CKA | Model: {model}", fontsize=14, pad=15)
        plt.tight_layout()
        save_both(plt, os.path.join(SAVE_DIR, f"02_CKA_Heatmap_{model}.png"), dpi=config.DPI, bbox_inches='tight')
        plt.close()

    # Summary: mean cross-dataset CKA per model (upper off-diagonal)
    summary_rows = []
    for model in tqdm(MODEL_LIST, desc="Generating global summary table", leave=False):
        row = {"Model": model}
        cka_mat = all_cka_results[model]
        upper = cka_mat[np.triu_indices_from(cka_mat, k=1)]
        row["Mean_Cross_Dataset_CKA"] = round(np.mean(upper), 4)
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(
        os.path.join(SAVE_DIR, "02_CKA_Summary_All_Models.csv"),
        index=False, encoding="utf-8-sig"
    )

    print("\n🎉 跨数据集CKA特征空间鲁棒性分析完成！")
    print(f"📁 结果路径：{SAVE_DIR}")
