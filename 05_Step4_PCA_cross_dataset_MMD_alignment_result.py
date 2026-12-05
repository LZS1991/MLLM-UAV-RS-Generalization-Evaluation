import os

import pandas as pd
import numpy as np

from utils.config import Config

config = Config()
# -------------------------- 配置参数 --------------------------
# 原汇总表路径（对应原脚本的SAVE_DIR + multi_dataset_pca_var_mmd_summary.csv）
SUMMARY_CSV_PATH = config.RESULT_DIR + "./results/05_Step2_cross_dataset_PCA_comparison/multi_dataset_pca_var_mmd_summary.csv"
# 新MMD2结果保存路径
MMD_OUTPUT_PATH = config.RESULT_DIR + "./results/05_Step4_PCA_Result/02_cross_dataset_MMD_alignment.csv"
os.makedirs(os.path.dirname(MMD_OUTPUT_PATH), exist_ok=True)

# -------------------------- 核心处理逻辑 --------------------------
def extract_mmd2_results(summary_path, output_path):
    # 读取原汇总表
    df = pd.read_csv(summary_path, encoding="utf-8-sig")

    # 筛选有效数据：仅保留数据集配对（排除all_datasets）、且为映射PCA/联合PCA的MMD值
    # 注：原脚本中映射PCA和联合PCA的MMD值相同，只需取其中一种即可
    valid_df = df[
        (df["pair"] != "all_datasets") &  # 排除全数据集行
        (df["type"] == "映射PCA")  # 只取映射PCA的MMD值（和联合PCA值一致）
        ].copy()

    # 保留核心列：模型名、数据集组合、MMD2值
    core_df = valid_df[["model_name", "pair", "mmd"]].rename(columns={"mmd": "MMD2"})

    # 重塑数据：行=模型名，列=数据集组合，值=MMD2
    mmd_pivot = core_df.pivot(
        index="model_name",  # 纵轴：模型
        columns="pair",  # 横轴：数据集组合
        values="MMD2"  # 值：MMD2结果
    )

    # 填充NaN（如果有模型未覆盖某些数据集组合）
    mmd_pivot = mmd_pivot.fillna(np.nan)

    # 重置索引（让model_name成为列，更易阅读）
    mmd_pivot = mmd_pivot.reset_index()

    # 保存到新CSV
    mmd_pivot.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"✅ MMD2结果已保存至：{output_path}")
    return mmd_pivot


# -------------------------- 执行主函数 --------------------------
if __name__ == "__main__":
    # 提取并保存MMD2结果
    mmd_result_df = extract_mmd2_results(SUMMARY_CSV_PATH, MMD_OUTPUT_PATH)

    # 打印预览
    print("\n📌 MMD2结果预览：")
    print(mmd_result_df)

    # 可选：打印每个模型的MMD2统计信息
    print("\n📊 各模型MMD2统计（均值）：")
    model_mmd_mean = mmd_result_df.set_index("model_name").mean(axis=1)
    for model, mean_mmd in model_mmd_mean.items():
        print(f"{model}: 平均MMD2 = {mean_mmd:.6f}")