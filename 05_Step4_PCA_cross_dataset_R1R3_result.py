import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import os
from tqdm import tqdm
from utils.config import Config

config = Config()

# -------------------------- 核心配置（与原代码完全一致） --------------------------
# PCA参数（必须和05_Step1_single_dataset_PCA_analysis.py保持统一）
PCA_N_COMPONENTS = 50
CUMULATIVE_PC_NUM = 3  # 固定计算R3（前3维累积贡献率）

# 原始特征路径（复用Step1的特征文件）
FEATURE_ROOT = config.RESULT_DIR + "cache/00_Step1_VFM_classification_extraction_features/"
# 最终CSV保存路径
OUTPUT_CSV = config.RESULT_DIR + "results/05_Step4_PCA_Result/03_cross_dataset_R1R3_result.csv"
os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)


# -------------------------- 工具函数 --------------------------
def load_features(model_key, dataset_name):
    """加载并标准化特征（与原代码预处理一致）"""
    feat_path = os.path.join(FEATURE_ROOT, f"{model_key}_{dataset_name}_feat.npy")
    features = np.load(feat_path)
    scaler = StandardScaler()
    return scaler.fit_transform(features)


def compute_mixed_pca(features_mixed):
    """计算混合数据的PCA，返回r1和R3指标"""
    pca = PCA(n_components=PCA_N_COMPONENTS)
    pca.fit(features_mixed)
    ratios = pca.explained_variance_ratio_
    r1 = round(ratios[0], 4)
    R3 = round(ratios[:CUMULATIVE_PC_NUM].sum(), 4)
    return r1, R3


# -------------------------- 主流程 --------------------------
if __name__ == "__main__":
    config = Config()
    models = list(config.VFM_MODELS.keys())
    datasets = config.CLS_IMAGE_NAMES
    # 生成所有数据集两两组合（不重复）
    dataset_pairs = [(d1, d2) for i, d1 in enumerate(datasets) for d2 in datasets[i + 1:]]

    # 存储所有结果：{模型名: {数据对_r1: 值, 数据对_R3: 值}}
    result_dict = {model: {} for model in models}

    # 遍历所有数据集对 + 所有模型
    for d1, d2 in tqdm(dataset_pairs, desc="处理数据集对"):
        pair_name = f"{d1}+{d2}"
        col_r1 = f"{pair_name}_r1"
        col_r3 = f"{pair_name}_R3"

        for model in models:
            try:
                # 1. 加载两个数据集的特征
                feat1 = load_features(model, d1)
                feat2 = load_features(model, d2)
                # 2. 合并特征
                mixed_feat = np.vstack([feat1, feat2])
                # 3. 计算PCA指标
                r1, R3 = compute_mixed_pca(mixed_feat)
                # 4. 存入结果
                result_dict[model][col_r1] = r1
                result_dict[model][col_r3] = R3
            except Exception as e:
                print(f"警告：{model} | {pair_name} 计算失败: {e}")
                result_dict[model][col_r1] = np.nan
                result_dict[model][col_r3] = np.nan

    # 转换为DataFrame（纵轴=模型，横轴=所有数据对的r1/R3）
    df = pd.DataFrame.from_dict(result_dict, orient="index")
    # 保存为CSV
    df.to_csv(OUTPUT_CSV, encoding="utf-8-sig")

    # 打印结果
    print("\n✅ 计算完成！仅输出最终汇总CSV")
    print(f"📄 保存路径：{OUTPUT_CSV}")
    print(f"📊 模型数量：{len(models)} | 数据集对数量：{len(dataset_pairs)}")
    print("\n📌 表格预览（模型=行，数据集对r1/R3=列）：")
    print(df.head())