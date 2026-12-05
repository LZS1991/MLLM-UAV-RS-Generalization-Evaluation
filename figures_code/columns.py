# -*- coding: utf-8 -*-
"""Chinese to English column-name normalisation for the curated tables.

The table exports used by the figure and table scripts were produced with Chinese
column headers. Editing those exports would break their provenance against the
manuscript, so instead every reader passes its data frame through ``rename_cn``
once, immediately after loading. The rest of the code base then works with English
identifiers while the source tables stay exactly as exported.

Only column names are translated. Cell values are left untouched, because several
scripts branch on value literals such as the Chinese words for yes, no, none and
all, and rewriting those values would silently change downstream logic.

Usage
    from columns import rename_cn
    df = pd.read_csv(path)
    df = rename_cn(df)
"""

import pandas as pd

CN_TO_EN = {
    # identity columns
    "模型名称": "model_name",
    "数据集名称": "dataset_name",
    "数据集": "dataset",
    "模型": "model",
    "域": "domain",
    "范式": "paradigm",
    "图像名称": "image_name",
    "图像类型": "image_type",
    # paradigm x domain group labels
    "遥感场景": "rs_scene",
    "自然场景": "natural_scene",
    # PCA variance-concentration indicators, split by domain
    "遥感_平均LC": "rs_mean_LC",
    "遥感_平均H_spec": "rs_mean_H_spec",
    "遥感_平均SD": "rs_mean_SD",
    "自然_平均LC": "natural_mean_LC",
    "自然_平均H_spec": "natural_mean_H_spec",
    "自然_IB_ratio": "natural_IB_ratio",
    # information-bottleneck quantities
    "遥感_I(X;F)": "rs_I_XF",
    "遥感_I(F;Y)": "rs_I_FY",
    "遥感_IB_ratio": "rs_IB_ratio",
    "遥感_成功数": "rs_success_count",
    "自然_成功数": "natural_success_count",
    # object-level separability
    "类内平均距离(a)": "mean_intra_class_distance_a",
    "类间平均距离(b)": "mean_inter_class_distance_b",
    "Fisher判别比(b/a)": "fisher_ratio_b_over_a",
    "遥感场景_平均距离比": "rs_scene_mean_distance_ratio",
    "自然场景_平均距离比": "natural_scene_mean_distance_ratio",
    "距离比差异(遥感-自然)": "distance_ratio_diff_rs_minus_natural",
    # clustering averages
    "NMI_均值": "nmi_mean",
    "ARI_均值": "ari_mean",
    "Silhouette_均值": "silhouette_mean",
    # feature-cache metadata
    "各阶段特征信息": "per_stage_feature_info",
    "阶段数": "n_stages",
    "支撑数据": "supporting_data",
    # image attribute descriptors
    "信息强度(总方差)": "information_strength_total_variance",
    "空间规整性(平均最近邻距离)": "spatial_regularity_mean_nn_distance",
    "分布集中度(平均半径)": "distribution_concentration_mean_radius",
    "分布集中度(半径标准差)": "distribution_concentration_radius_std",
    "信息均衡度": "information_balance",
    "局部平滑性": "local_smoothness",
    # robustness summaries, full set versus GFM and MTP excluded
    "完整集合_优势比": "full_set_odds_ratio",
    "排除GFM/MTP_优势比": "excl_GFMMTP_odds_ratio",
    "完整集合_范式MI": "full_set_paradigm_MI",
    "完整集合_域MI": "full_set_domain_MI",
    "完整集合_更强": "full_set_stronger",
    "完整集合_域领先数/5": "full_set_domain_lead_count_of_5",
    "完整集合_结论": "full_set_conclusion",
    "排除GFM/MTP_范式MI": "excl_GFMMTP_paradigm_MI",
    "排除GFM/MTP_域MI": "excl_GFMMTP_domain_MI",
    "排除GFM/MTP_更强": "excl_GFMMTP_stronger",
    "排除GFM/MTP_域领先数/5": "excl_GFMMTP_domain_lead_count_of_5",
    "排除GFM/MTP_结论": "excl_GFMMTP_conclusion",
}

# Inverse map, for writers that have to emit a table expected by an external
# consumer which still keys on the Chinese header.
EN_TO_CN = {v: k for k, v in CN_TO_EN.items()}


def rename_cn(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with Chinese column names mapped to English ones.

    Columns that are already English, or that are not in the map, are left as they
    are, so the function is safe to call unconditionally on every loaded table.
    """
    return df.rename(columns=lambda c: CN_TO_EN.get(str(c), c))


def rename_en(df: pd.DataFrame) -> pd.DataFrame:
    """Inverse of rename_cn, used only when a downstream consumer needs the
    original Chinese header."""
    return df.rename(columns=lambda c: EN_TO_CN.get(str(c), c))
