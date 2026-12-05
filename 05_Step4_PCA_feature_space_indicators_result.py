import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from utils.config import Config  # 复用原配置文件保证数据集/模型名称一致性

# -------------------------- 配置参数 --------------------------
config = Config()
# 原PCA分析结果保存目录（需和05_Step1_single_dataset_PCA_analysis.py中的SAVE_DIR一致）
PCA_RESULT_DIR = config.RESULT_DIR + "./results/05_Step1_single_dataset_PCA_analysis/"
# 输出CSV文件路径
OUTPUT_CSV_PATH = config.RESULT_DIR + "./results/05_Step4_PCA_Result/01_feature_space_indicators_result.csv"
# 确保输出目录存在
os.makedirs(os.path.dirname(OUTPUT_CSV_PATH), exist_ok=True)


# -------------------------- 核心函数 --------------------------
def load_pca_metrics(model_key, dataset_name, result_dir):
    """加载单个模型-数据集组合的PCA指标"""
    metrics_path = os.path.join(
        result_dir,
        f"{model_key}_{dataset_name}_metrics.npy"
    )
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"指标文件不存在：{metrics_path}")

    # 加载numpy保存的字典
    metrics = np.load(metrics_path, allow_pickle=True).item()
    return {
        "R1": metrics["r1"],  # PC1方差贡献率
        "R3": metrics["R3"]  # 方差熵
    }


def collect_all_metrics(result_dir):
    """收集所有模型-数据集组合的R1和H_var指标"""
    all_metrics = []

    # 遍历所有模型和数据集（和原脚本保持一致）
    for model_key in tqdm(config.VFM_MODELS.keys(), desc="收集PCA指标"):
        for dataset_name in config.CLS_IMAGE_NAMES:
            try:
                metrics = load_pca_metrics(model_key, dataset_name, result_dir)
                all_metrics.append({
                    "模型名称": model_key,
                    "数据集名称": dataset_name,
                    "R1": round(metrics["R1"], 4),
                    "R3": round(metrics["R3"], 4)
                })
            except Exception as e:
                print(f"⚠️ 处理 {model_key}-{dataset_name} 失败: {str(e)}")
                continue

    return all_metrics


def reshape_to_pivot_table(metrics_list):
    """将长格式数据重塑为透视表（纵轴=模型，横轴=数据集+指标）"""
    # 转换为DataFrame
    df = pd.DataFrame(metrics_list)

    # 1. 先将数据拆分为R1和H_var两个透视表
    pivot_r1 = df.pivot(
        index="模型名称",
        columns="数据集名称",
        values="R1"
    ).round(4)
    pivot_r3 = df.pivot(
        index="模型名称",
        columns="数据集名称",
        values="R3"
    ).round(4)

    # 2. 重命名列名（添加指标类型）
    pivot_r1.columns = [f"{col}_R1" for col in pivot_r1.columns]
    pivot_r3.columns = [f"{col}_R3" for col in pivot_r3.columns]

    # 3. 合并两个透视表（按模型名称）
    merged_df = pd.concat([pivot_r1, pivot_r3], axis=1)

    # 4. 排序列（先所有数据集的R1，再所有数据集的H_var）
    dataset_names = df["数据集名称"].unique()
    sorted_columns = []
    for ds in dataset_names:
        sorted_columns.append(f"{ds}_R1")
    for ds in dataset_names:
        sorted_columns.append(f"{ds}_R3")
    merged_df = merged_df[sorted_columns]

    return merged_df


# -------------------------- 主流程 --------------------------
if __name__ == "__main__":
    # 1. 收集所有指标
    metrics_list = collect_all_metrics(PCA_RESULT_DIR)
    if not metrics_list:
        raise ValueError("未收集到任何PCA指标，请检查结果目录是否正确")

    # 2. 重塑为目标格式
    pivot_df = reshape_to_pivot_table(metrics_list)

    # 3. 保存到CSV
    pivot_df.to_csv(OUTPUT_CSV_PATH, encoding="utf-8-sig")  # utf-8-sig兼容Excel

    # 4. 打印结果信息
    print(f"\n✅ 指标汇总完成！")
    print(f"📊 输出文件路径：{OUTPUT_CSV_PATH}")
    print(f"📈 包含模型数量：{len(pivot_df.index)}")
    print(f"📋 包含列数（数据集×指标）：{len(pivot_df.columns)}")

    # 打印预览
    print("\n📌 结果预览：")
    print(pivot_df.head())