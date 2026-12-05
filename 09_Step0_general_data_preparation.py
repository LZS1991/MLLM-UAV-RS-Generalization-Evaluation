#!/usr/bin/env python3
"""
09_Step0：通用数据准备：模型级聚合
============================================
功能:
  1. 读取 05_Step1 单数据集PCA指标 (r1, R3, H_var, R_mean)
  2. 读取 05_Step2 跨数据集MMD指标
  3. 生成两个DataFrame:
     - df_per_dataset: (N_models × N_datasets, *) per-model-per-dataset粒度
     - df_per_model:   (N_models, *)          模型级聚合
  4. 供 §9.1 Spearman / §9.2 Cohen's d / §9.3 MI / §9.4 Wilcoxon 使用

对应文档: 实验流程_Pretraining_Paradigm_FeatureSpace.md §9.0
"""

import os
import sys
import numpy as np
import pandas as pd

# ---------- 添加项目根目录到 path ----------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ---------- 尝试从 utils.config 导入, 失败则使用硬编码 ----------

from utils.config import Config

config = Config()
RESULT_DIR = getattr(config, 'RESULT_DIR', './')
VFM_MODELS = config.VFM_MODELS
CLS_IMAGE_NAMES = config.CLS_IMAGE_NAMES

# ---------- 路径配置（与05_Step1/05_Step2保持一致） ----------
STEP1_RESULT_DIR = os.path.join(RESULT_DIR, "results", "05_Step1_single_dataset_PCA_analysis")
STEP2_RESULT_DIR = os.path.join(RESULT_DIR, "results", "05_Step2_cross_dataset_PCA_comparison")
OUTPUT_DIR = os.path.join(RESULT_DIR, "results", "09_Step0_general_data_preparation")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_pca_metrics():
    """
    从 Step1 结果加载各模型-数据集的PCA指标.
    返回: {model_name: {dataset_name: {r1, R3, H_var, R_mean}}}
    """
    pca_metrics_dict = {}
    for model_key in VFM_MODELS:
        datasets_metrics = {}
        for ds_name in CLS_IMAGE_NAMES:
            metric_path = os.path.join(
                STEP1_RESULT_DIR, f"{model_key}_{ds_name}_metrics.npy"
            )
            if not os.path.exists(metric_path):
                print(f"  [警告] 未找到: {metric_path}")
                continue
            try:
                metrics = np.load(metric_path, allow_pickle=True).item()
                datasets_metrics[ds_name] = {
                    "r1": float(metrics.get("r1", np.nan)),
                    "R3": float(metrics.get("R3", np.nan)),
                    "H_var": float(metrics.get("H_var", np.nan)),
                    "R_mean": float(metrics.get("R_mean", np.nan)),
                }
            except Exception as e:
                print(f"  [错误] 读取 {metric_path}: {e}")
        if datasets_metrics:
            pca_metrics_dict[model_key] = datasets_metrics
    return pca_metrics_dict


def load_mmd_dict():
    """
    从 Step2 汇总表提取模型级MMD均值和标准差.
    返回:
        mmd_mean_dict: {model_name: mmd_mean}
        mmd_std_dict: {model_name: mmd_std}
    """
    summary_csv = os.path.join(STEP2_RESULT_DIR, "multi_dataset_pca_var_mmd_summary.csv")
    if not os.path.exists(summary_csv):
        print(f" [警告] 未找到 MMD 汇总表: {summary_csv}，MMD列将为NaN")
        return {m: np.nan for m in VFM_MODELS}, {m: np.nan for m in VFM_MODELS}

    df = pd.read_csv(summary_csv, encoding="utf-8-sig")

    # 筛选联合PCA的有效成对组合
    df_pairs = df[(df["type"] == "联合PCA") & (df["pair"] != "all_datasets")]

    # 按模型分组，同时计算均值和标准差
    grouped = df_pairs.groupby("model_name")["mmd"].agg(['mean', 'std'])

    # 转换为字典
    mmd_mean_dict = grouped['mean'].to_dict()
    mmd_std_dict = grouped['std'].to_dict()

    # 补全缺失模型
    for m in VFM_MODELS:
        if m not in mmd_mean_dict:
            mmd_mean_dict[m] = np.nan
            mmd_std_dict[m] = np.nan

    return mmd_mean_dict, mmd_std_dict


def build_dataframes(pca_metrics_dict, mmd_mean_dict, mmd_std_dict):
    """
    构建两个DataFrame:
    - df_per_dataset: per-model-per-dataset (N_models * N_datasets 行)
    - df_per_model: model-level aggregation (N_models 行)
    """
    # ---- df_per_dataset (234行, 9列数据集 × 26模型) ----
    rows_ds = []
    for model_name, cfg in VFM_MODELS.items():
        if model_name not in pca_metrics_dict:
            continue
        for ds_name, m in pca_metrics_dict[model_name].items():
            rows_ds.append({
                "model": model_name,
                "dataset": ds_name,
                "r1": m["r1"],
                "R3": m["R3"],
                "H_var": m["H_var"],
                "R_mean": m["R_mean"],
                "paradigm": cfg.get("paradigm", ""),
                "domain": cfg.get("domain", ""),
            })
    df_per_dataset = pd.DataFrame(rows_ds)

    # ---- df_per_model (26行, 模型级聚合) ----
    agg = df_per_dataset.groupby("model").agg(
        r1_mean=("r1", "mean"),
        r1_std=("r1", "std"),
        R3_mean=("R3", "mean"),
        R3_std=("R3", "std"),
        H_var_mean=("H_var", "mean"),
        H_var_std=("H_var", "std"),
        R_mean_mean=("R_mean", "mean"),
        R_mean_std=("R_mean", "std"),
    ).reset_index()

    # 追加 MMD 指标 (均值和标准差)
    agg["MMD_mean"] = agg["model"].map(mmd_mean_dict)
    agg["MMD_std"] = agg["model"].map(mmd_std_dict)

    # 追加模型属性
    for model_name in agg["model"]:
        cfg = VFM_MODELS.get(model_name, {})
        agg.loc[agg["model"] == model_name, "paradigm"] = cfg.get("paradigm", "")
        agg.loc[agg["model"] == model_name, "domain"] = cfg.get("domain", "")

    df_per_model = agg
    return df_per_dataset, df_per_model

def main():
    print("=" * 60)
    print("09_Step0: 通用数据准备 — 模型级聚合")
    print("=" * 60)

    # 1. 加载PCA指标
    print("\n[1/4] 加载单数据集PCA指标...")
    pca_metrics_dict = load_pca_metrics()
    n_models = len(pca_metrics_dict)
    n_obs = sum(len(v) for v in pca_metrics_dict.values())
    print(f" 加载了 {n_models} 个模型, 共 {n_obs} 个(model, dataset)观测")

    # 2. 加载MMD (注意这里接收两个返回值)
    print("\n[2/4] 加载跨数据集MMD...")
    mmd_mean_dict, mmd_std_dict = load_mmd_dict()
    n_mmd = sum(1 for v in mmd_mean_dict.values() if not np.isnan(v))
    print(f" 加载了 {n_mmd} 个模型的MMD值")

    # 3. 构建DataFrame (注意这里传递两个参数)
    print("\n[3/4] 构建DataFrame...")
    df_per_dataset, df_per_model = build_dataframes(pca_metrics_dict, mmd_mean_dict, mmd_std_dict)
    print(f" df_per_dataset: {df_per_dataset.shape} (per-model-per-dataset)")
    print(f" df_per_model: {df_per_model.shape} (model-level aggregation)")

    # 4. 保存
    print("\n[4/4] 保存结果...")
    ds_path = os.path.join(OUTPUT_DIR, "feature_space_metrics_summary_per_dataset.csv")
    m_path = os.path.join(OUTPUT_DIR, "feature_space_metrics_summary_per_model.csv")
    df_per_dataset.to_csv(ds_path, index=False, encoding="utf-8-sig")
    df_per_model.to_csv(m_path, index=False, encoding="utf-8-sig")
    print(f" df_per_dataset → {ds_path}")
    print(f" df_per_model → {m_path}")

    # 摘要
    print(f"\n{'=' * 60}")
    print("df_per_model 预览 (前10行):")
    print(df_per_model.head(10).to_string())
    print(f"\n✅ 09_Step0 完成!")

if __name__ == "__main__":
    main()
