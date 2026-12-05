#!/usr/bin/env python3
"""
结果保存工具（仿 04_Step2_Scene_complexity_analysis.py 的保存范式）
==================================================================

参考代码的保存范式：
- save_all_results(): JSON 完整结构化结果（json.dump, ensure_ascii=False）
- generate_summary_table(): 汇总表 DataFrame.to_csv(index=False, float_format='%.4f')

本工具统一封装：
- save_json(): JSON 完整结果
- save_csv(): 汇总表 / DataFrame
- save_single_dataset_result(): 单个 (model, dataset) 的中间结果
- aggregate_to_summary(): 跨模型跨数据集的汇总
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional, List

def _json_default(obj):
    """
    让 json.dump 支持 numpy 常见类型。
    """
    if isinstance(obj, np.floating):
        return float(obj)

    if isinstance(obj, np.integer):
        return int(obj)

    if isinstance(obj, np.bool_):
        return bool(obj)

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, np.complexfloating):
        return [float(obj.real), float(obj.imag)]

    raise TypeError(
        f"Object of type {obj.__class__.__name__} is not JSON serializable"
    )

def save_json(data: Any, save_path: str) -> None:
    """
    保存完整结果为 JSON 文件（与参考代码 04_Step2_* 的 save_all_results 完全一致）

    Parameters
    ----------
    data : Any
        待保存的数据（dict / list / 嵌套结构）
    save_path : str
        完整保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=4,
            ensure_ascii=False,
            default=_json_default
        )

    print(f"\n✅ 完整结果已保存至: {save_path}")


def save_csv(
    df: pd.DataFrame,
    save_path: str,
    float_format: str = '%.4f'
) -> None:
    """
    保存 DataFrame 为 CSV 文件（与参考代码一致）

    Parameters
    ----------
    df : pd.DataFrame
    save_path : str
    float_format : str
        浮点数格式，默认保留 4 位小数
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False, float_format=float_format)
    print(f"📈 汇总表已保存至: {save_path}")


def save_dict_as_npz(data: Dict[str, np.ndarray], save_path: str) -> None:
    """
    保存 numpy 数组字典为 .npz（用于保存中间结果，如特征矩阵、频段能量等）
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    np.savez_compressed(save_path, **data)
    print(f"💾 中间结果已保存至: {save_path}.npz")


def aggregate_to_summary(
    all_results: Dict[str, Dict[str, Any]],
    metric_keys: List[str],
    group_key: str = 'group',
    group_field_path: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    将嵌套的 all_results 聚合为汇总表（与参考代码 generate_summary_table 风格一致）

    Parameters
    ----------
    all_results : dict
        {model_key: {category: {dataset: {metric: value, ...}}}}
    metric_keys : list
        需要聚合的指标键名
    group_key : str
        分组字段名（来自 config.VFM_MODELS）
    group_field_path : list, optional
        如果 group 在嵌套字典中，指定访问路径，如 ['metadata', 'group']

    Returns
    -------
    summary_df : pd.DataFrame
        跨模型跨数据集的汇总表
    """
    summary_rows = []
    for model_key, model_data in all_results.items():
        row = {'模型名称': model_key}

        # 提取分组信息
        if group_field_path:
            group = model_data
            for k in group_field_path:
                group = group.get(k, 'Unknown')
        else:
            row[group_key] = model_data.get(group_key, 'Unknown')
            group = row[group_key]

        # 跨数据集聚合
        all_values = {k: [] for k in metric_keys}
        for category, cat_data in model_data.items():
            if not isinstance(cat_data, dict):
                continue
            for dataset, ds_data in cat_data.items():
                if not isinstance(ds_data, dict):
                    continue
                for mk in metric_keys:
                    if mk in ds_data and ds_data[mk] is not None:
                        val = ds_data[mk]
                        if isinstance(val, (int, float, np.floating)):
                            all_values[mk].append(val)

        for mk, vals in all_values.items():
            row[f'{mk}_mean'] = round(float(np.mean(vals)), 4) if vals else np.nan
            row[f'{mk}_std'] = round(float(np.std(vals)), 4) if vals else np.nan
            row[f'{mk}_n'] = len(vals)

        summary_rows.append(row)

    return pd.DataFrame(summary_rows)


def print_summary_table(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    title: str = "汇总对比"
) -> None:
    """
    打印汇总表（与参考代码末尾打印风格一致）
    """
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    if columns:
        valid_cols = [c for c in columns if c in df.columns]
        print(df[valid_cols].to_string(index=False))
    else:
        print(df.to_string(index=False))
    print("=" * 80)
