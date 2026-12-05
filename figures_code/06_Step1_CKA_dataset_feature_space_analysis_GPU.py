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
FEATURE_PATH = config.RESULT_DIR + "cache/00_Step1_VFM_classification_extraction_features/"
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


# ===================== Main logic =====================
if __name__ == "__main__":
    config = Config()
    MODEL_LIST = list(config.VFM_MODELS.keys())
    DATASET_LIST = config.CLS_IMAGE_NAMES
    n_models = len(MODEL_LIST)

    print(f"✅ 加载完成：模型数={n_models} | 数据集数={len(DATASET_LIST)}")
    all_cka_results = {}

    # Iterate over datasets
    for dataset in tqdm(DATASET_LIST, desc="Computing CKA per dataset"):
        cka_matrix = np.zeros((n_models, n_models))
        total_pairs = (n_models * (n_models - 1)) // 2
        pair_counter = 0
        pbar_pairs = tqdm(total=total_pairs, desc=f"🔍 {dataset} - 模型配对计算", leave=False)

        for i, model_a in enumerate(MODEL_LIST):
            feat_a = load_model_features(model_a, dataset)
            for j, model_b in enumerate(MODEL_LIST):
                if i > j:
                    cka_matrix[i, j] = cka_matrix[j, i]
                    continue
                if i == j:
                    cka_matrix[i, j] = 1.0
                    continue

                feat_b = load_model_features(model_b, dataset)
                min_samples = min(feat_a.shape[0], feat_b.shape[0])
                # Replace with fast CKA
                cka_matrix[i, j] = linear_cka_fast(feat_a[:min_samples], feat_b[:min_samples])

                pair_counter += 1
                pbar_pairs.update(1)

        pbar_pairs.close()
        all_cka_results[dataset] = cka_matrix

        # Save CSV
        df_cka = pd.DataFrame(cka_matrix, index=MODEL_LIST, columns=MODEL_LIST)
        df_cka.to_csv(os.path.join(SAVE_DIR, f"01_CKA_Matrix_{dataset}.csv"), encoding="utf-8-sig")

        # Plot heatmap
        plt.figure(figsize=(n_models * 0.9, n_models * 0.8))
        sns.heatmap(df_cka, annot=True, fmt=".3f", cmap=get_cmap("sequential_pos"), vmin=0, vmax=1, linewidths=0.5)
        plt.title(f"CKA Feature Similarity | Dataset: {dataset}", fontsize=14, pad=15)
        plt.tight_layout()
        save_both(plt, os.path.join(SAVE_DIR, f"01_CKA_Heatmap_{dataset}.png"), dpi=config.DPI, bbox_inches='tight')
        plt.close()

    # Summary table
    summary_rows = []
    for ds in tqdm(DATASET_LIST, desc="Generating global summary table", leave=False):
        row = {"Dataset": ds}
        cka_mat = all_cka_results[ds]
        upper = cka_mat[np.triu_indices_from(cka_mat, k=1)]
        row["Mean_CKA"] = round(np.mean(upper), 4)
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(os.path.join(SAVE_DIR, "01_CKA_Summary_All_Datasets.csv"), index=False,
                                      encoding="utf-8-sig")

    print("\n🎉 CKA特征空间分析完成！")
    print(f"📁 结果路径：{SAVE_DIR}")
