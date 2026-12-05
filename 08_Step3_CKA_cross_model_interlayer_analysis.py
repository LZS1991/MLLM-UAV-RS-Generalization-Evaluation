import os
import warnings
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from utils.config import Config

# 屏蔽无关警告
warnings.filterwarnings("ignore", category=UserWarning)

# ===================== 基础配置 =====================
config = Config()
# 层特征根路径（需与08_Step1_layer_depth_effect_analysis中的路径一致）
LAYER_FEATURE_ROOT = config.vfm_feature_cache_dir_cls_ms
# 结果保存目录
SAVE_DIR = config.RESULT_DIR + "results/08_Step3_CKA_cross_model_interlayer_analysis/"
os.makedirs(SAVE_DIR, exist_ok=True)

# GPU/CPU自动检测
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ 计算设备: {DEVICE}")

# ===================== 核心函数 =====================
def linear_cka_fast(X: np.ndarray, Y: np.ndarray) -> float:
    """
    极速线性CKA（GPU加速，无Gram矩阵）
    来自06_Step1_CKA_dataset_feature_space_analysis_GPU.py
    """
    X = torch.from_numpy(X).float().to(DEVICE)
    Y = torch.from_numpy(Y).float().to(DEVICE)

    # 中心化
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    # 核心计算
    norm_x = torch.linalg.norm(X.T @ X) ** 2
    norm_y = torch.linalg.norm(Y.T @ Y) ** 2
    cross = torch.linalg.norm(X.T @ Y) ** 2

    cka = cross / torch.sqrt(norm_x * norm_y)
    return round(float(cka.cpu().item()), 4)


def load_single_layer_features(root_path, model_name, dataset_name, stage):
    """
    加载单个模型-数据集-层的特征（简化自08_Step1_layer_depth_effect_analysis）
    返回：标准化后的特征矩阵
    """
    feature_path = os.path.join(root_path, dataset_name, model_name)
    all_features = []

    # 遍历类别文件夹
    for cls_dir in os.listdir(feature_path):
        cls_path = os.path.join(feature_path, cls_dir)
        if not os.path.isdir(cls_path):
            continue

        # 匹配stage特征文件
        feat_file = [f for f in os.listdir(cls_path) if f"merged_stage_{stage}" in f and f.endswith(".npy")]
        if len(feat_file) == 0:
            continue

        feat = np.load(os.path.join(cls_path, feat_file[0]))
        all_features.append(feat)

    if len(all_features) == 0:
        return None

    # 合并+标准化
    all_features = np.concatenate(all_features, axis=0)
    scaler = StandardScaler()
    all_features = scaler.fit_transform(all_features)
    return all_features


def align_samples(X: np.ndarray, Y: np.ndarray, seed: int = 42) -> tuple:
    """
    样本数对齐（跨模型层特征样本数可能不同）
    来自06_Step2_CKA_model_feature_space_analysis_GPU.py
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


def find_convergence_layer(cka_matrix, layers_a, layers_b, threshold=0.9):
    """
    识别收敛层：两模型CKA > threshold的最早层对
    返回：(model_a_layer, model_b_layer, cka_value) 或 None
    """
    # 按层索引顺序遍历（保证"最早"）
    for i, la in enumerate(layers_a):
        for j, lb in enumerate(layers_b):
            if cka_matrix[i, j] > threshold:
                return (la, lb, cka_matrix[i, j])
    return None


# ===================== 主逻辑 =====================
def main():
    # 1. 获取配置信息
    MODEL_LIST = list(config.VFM_MODELS.keys())
    DATASET_LIST = config.CLS_IMAGE_NAMES
    n_models = len(MODEL_LIST)

    # 收敛层结果存储
    convergence_results = []

    print(f"✅ 配置加载完成：模型数={n_models} | 数据集数={len(DATASET_LIST)}")
    print(f"📁 结果保存路径：{SAVE_DIR}")

    # 2. 遍历所有模型对
    total_model_pairs = (n_models * (n_models - 1)) // 2
    pbar_models = tqdm(total=total_model_pairs, desc="📊 跨模型层CKA分析")

    for i, model_a in enumerate(MODEL_LIST):
        # 获取模型A的输出层索引
        layers_a = config.VFM_MODELS[model_a].get("out_indices", None)
        if not layers_a:
            print(f"⚠️ {model_a} 无输出层配置，跳过")
            continue

        for j, model_b in enumerate(MODEL_LIST):
            # 只处理上三角对（i<j），避免重复计算
            if i >= j:
                continue

            # 获取模型B的输出层索引
            layers_b = config.VFM_MODELS[model_b].get("out_indices", None)
            if not layers_b:
                print(f"⚠️ {model_b} 无输出层配置，跳过")
                pbar_models.update(1)
                continue

            # 遍历数据集
            for dataset in DATASET_LIST:
                # 初始化层间CKA矩阵
                cka_matrix = np.zeros((len(layers_a), len(layers_b)))
                layer_pair_counter = 0
                total_layer_pairs = len(layers_a) * len(layers_b)

                # 遍历模型A的层
                for la_idx, la in enumerate(layers_a):
                    # 加载模型A当前层特征
                    feat_a = load_single_layer_features(LAYER_FEATURE_ROOT, model_a, dataset, la)
                    if feat_a is None:
                        print(f"⚠️ {model_a}-{dataset}-stage{la} 无特征，跳过")
                        continue

                    # 遍历模型B的层
                    for lb_idx, lb in enumerate(layers_b):
                        # 加载模型B当前层特征
                        feat_b = load_single_layer_features(LAYER_FEATURE_ROOT, model_b, dataset, lb)
                        if feat_b is None:
                            print(f"⚠️ {model_b}-{dataset}-stage{lb} 无特征，跳过")
                            continue

                        # 样本对齐
                        feat_a_align, feat_b_align = align_samples(feat_a, feat_b)

                        # 计算CKA
                        cka_matrix[la_idx, lb_idx] = linear_cka_fast(feat_a_align, feat_b_align)
                        layer_pair_counter += 1

                # 保存模型对-数据集的CKA矩阵
                cka_df = pd.DataFrame(
                    cka_matrix,
                    index=[f"layer_{la}" for la in layers_a],
                    columns=[f"layer_{lb}" for lb in layers_b]
                )
                cka_csv_name = f"CKA_Matrix_{model_a}_vs_{model_b}_{dataset}.csv"
                cka_df.to_csv(os.path.join(SAVE_DIR, cka_csv_name), encoding="utf-8-sig")

                # 识别收敛层
                conv_layer = find_convergence_layer(cka_matrix, layers_a, layers_b, threshold=0.9)
                convergence_results.append({
                    "Model_A": model_a,
                    "Model_B": model_b,
                    "Dataset": dataset,
                    "Convergence_Layer_A": conv_layer[0] if conv_layer else None,
                    "Convergence_Layer_B": conv_layer[1] if conv_layer else None,
                    "Convergence_CKA": conv_layer[2] if conv_layer else None,
                    "Has_Convergence": "Yes" if conv_layer else "No"
                })

            pbar_models.update(1)

    pbar_models.close()

    # 3. 保存收敛层结果
    conv_df = pd.DataFrame(convergence_results)
    conv_csv_name = "Convergence_Layers_All_Model_Pairs.csv"
    conv_df.to_csv(os.path.join(SAVE_DIR, conv_csv_name), index=False, encoding="utf-8-sig")

    # 4. 输出统计信息
    print("\n🎉 跨模型层间CKA分析完成！")
    print(f"📄 层间CKA矩阵已保存至：{SAVE_DIR}")
    print(f"📄 收敛层结果已保存至：{os.path.join(SAVE_DIR, conv_csv_name)}")

    # 收敛层统计
    conv_count = conv_df["Has_Convergence"].value_counts().get("Yes", 0)
    total_count = len(conv_df)
    print(f"\n📊 收敛层统计（CKA>0.9）：")
    print(f"   总模型对-数据集数：{total_count}")
    print(f"   存在收敛层的数量：{conv_count}")
    print(f"   收敛比例：{conv_count/total_count:.2%}")


if __name__ == "__main__":
    main()