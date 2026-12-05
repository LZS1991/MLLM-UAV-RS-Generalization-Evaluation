# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import os

os.environ["OMP_NUM_THREADS"] = "9"  # 数值可根据CPU核心数调整，建议设为CPU核心数或警告提示的数值

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import normalized_mutual_info_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from utils.config import Config, get_colors


# -------------------------- Core functions (no globals, parameters only) --------------------------
def load_layer_features(root_path, model_name, dataset_name, stage):
    """
    Load features for all classes of a given model, dataset and layer.
    Returns the feature matrix and labels.
    """
    feature_path = os.path.join(root_path, dataset_name, model_name)  # 路径：数据集/模型名称/类别
    all_features = []
    all_labels = []
    label_idx = 0

    # Iterate over category folders
    for cls_dir in os.listdir(feature_path):
        cls_path = os.path.join(feature_path, cls_dir)
        if not os.path.isdir(cls_path):
            continue

        # Match npy feature files for the current stage
        feat_file = [f for f in os.listdir(cls_path) if f"merged_stage_{stage}" in f and f.endswith(".npy")]
        if len(feat_file) == 0:
            print(f"警告：{cls_path} 未找到stage_{stage}的特征文件")
            continue

        feat = np.load(os.path.join(cls_path, feat_file[0]))
        all_features.append(feat)
        all_labels.extend([label_idx] * len(feat))
        label_idx += 1

    if len(all_features) == 0:
        return None, None, 0

    # Merge and standardize
    all_features = np.concatenate(all_features, axis=0)
    scaler = StandardScaler()
    all_features = scaler.fit_transform(all_features)
    all_labels = np.array(all_labels)

    return all_features, all_labels, label_idx


def calculate_pca_r3(features):
    """Compute PCA R3 (variance retained by the first three components)."""
    pca = PCA(n_components=3)
    pca.fit(features)
    return np.sum(pca.explained_variance_ratio_)


def calculate_knn_acc(features, labels, k):
    """Compute k-NN accuracy."""
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    return knn.score(X_test, y_test)


def calculate_clustering_nmi(features, labels, n_clusters):
    """Compute K-means clustering NMI."""
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    pred_labels = kmeans.fit_predict(features)
    return normalized_mutual_info_score(labels, pred_labels)


def plot_layer_curve(results_df, model_name, dataset_name, k_nn, figure_save_path, dpi=600):
    """Plot layer-depth curves with integer x ticks."""
    df = results_df[
        (results_df["model_name"] == model_name) &
        (results_df["dataset_name"] == dataset_name)
        ].sort_values("stage")

    stages = df["stage"].values
    r3 = df["pca_r3"].values
    knn_acc = df["knn_acc"].values
    nmi = df["nmi"].values

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"{model_name} - {dataset_name} Layer-wise Feature Analysis", fontsize=14)

    # PCA R₃
    axes[0].plot(stages, r3, marker='o', color='blue', label='PCA R₃')
    axes[0].set_xlabel("Layer Index (stage)")
    axes[0].set_ylabel("R₃ (Information Retention Efficiency)")
    axes[0].set_title("PCA R₃ Curve")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    # Set x ticks to stage values as integers
    axes[0].set_xticks(stages)
    axes[0].set_xticklabels([int(x) for x in stages])

    # k-NN
    axes[1].plot(stages, knn_acc, marker='s', color='orange', label=f"{k_nn}-NN Acc")
    axes[1].set_xlabel("Layer Index (stage)")
    axes[1].set_ylabel("Accuracy (Semantic Discriminability)")
    axes[1].set_title(f"{k_nn}-NN Accuracy Curve")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    # Set x ticks to stage values as integers
    axes[1].set_xticks(stages)
    axes[1].set_xticklabels([int(x) for x in stages])

    # NMI
    axes[2].plot(stages, nmi, marker='^', color='green', label='Clustering NMI')
    axes[2].set_xlabel("Layer Index (stage)")
    axes[2].set_ylabel("NMI (Semantic Separability)")
    axes[2].set_title("Clustering NMI Curve")
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    # Set x ticks to stage values as integers
    axes[2].set_xticks(stages)
    axes[2].set_xticklabels([int(x) for x in stages])

    plt.tight_layout()
    save_name = f"{model_name}_{dataset_name}_layer_curve.png"
    save_both(plt, os.path.join(figure_save_path, save_name), dpi=dpi, bbox_inches='tight')
    plt.close()


def plot_model_compare_curve(results_df, dataset_name, model_names, k_nn, figure_save_path, dpi=600):
    """
    Plot model comparison curves for one dataset.

    Args:
        results_df: DataFrame of all results.
        dataset_name: target dataset.
        model_names: models to compare.
        k_nn: number of neighbors.
        figure_save_path: figure output path.
        dpi: output resolution.
    """
    # Define colors and markers per model (extensible)
    _model_colors = get_colors(len(model_names))
    model_style = {
        model: {
            'color': _model_colors[i],
            'marker': ['o', 's', '^', 'd', 'v', '<', '>'][i % 7],
            'linestyle': '-'
        } for i, model in enumerate(model_names)
    }

    # Get stages common to all models
    all_stages = []
    for model in model_names:
        df = results_df[(results_df["model_name"] == model) & (results_df["dataset_name"] == dataset_name)]
        stages = df["stage"].values
        indexes = np.arange(len(stages))
        all_stages.extend(indexes)
    common_stages = sorted(list(set(all_stages)))  # 去重并排序

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"{dataset_name} - Multi-model Layer-wise Feature Comparison", fontsize=16)

    # Plot each metric
    # 1. PCA R3
    axes[0].set_title("PCA R₃ (Information Retention Efficiency)", fontsize=12)
    axes[0].set_xlabel("Layer Index (stage)", fontsize=10)
    axes[0].set_ylabel("R₃", fontsize=10)
    axes[0].grid(True, alpha=0.3)
    for model in model_names:
        df = results_df[(results_df["model_name"] == model) & (results_df["dataset_name"] == dataset_name)].sort_values(
            "stage")
        if df.empty:
            print(f"警告：{model} 在 {dataset_name} 无数据，跳过")
            continue
        stages = df["stage"].values
        indexes = np.arange(len(stages))
        r3 = df["pca_r3"].values
        axes[0].plot(indexes, r3,
                     marker=model_style[model]['marker'],
                     color=model_style[model]['color'],
                     linestyle=model_style[model]['linestyle'],
                     label=model)
    # Set x-axis
    axes[0].set_xticks(common_stages)
    axes[0].set_xticklabels([int(x) for x in common_stages])
    # Legend below the figure
    axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=len(model_names))

    # 2. k-NN Accuracy
    axes[1].set_title(f"{k_nn}-NN Accuracy (Semantic Discriminability)", fontsize=12)
    axes[1].set_xlabel("Layer Index (stage)", fontsize=10)
    axes[1].set_ylabel("Accuracy", fontsize=10)
    axes[1].grid(True, alpha=0.3)
    for model in model_names:
        df = results_df[(results_df["model_name"] == model) & (results_df["dataset_name"] == dataset_name)].sort_values(
            "stage")
        if df.empty:
            continue
        stages = df["stage"].values
        indexes = np.arange(len(stages))
        knn_acc = df["knn_acc"].values
        axes[1].plot(indexes, knn_acc,
                     marker=model_style[model]['marker'],
                     color=model_style[model]['color'],
                     linestyle=model_style[model]['linestyle'],
                     label=model)
    axes[1].set_xticks(common_stages)
    axes[1].set_xticklabels([int(x) for x in common_stages])
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=len(model_names))

    # 3. Clustering NMI
    axes[2].set_title("Clustering NMI (Semantic Separability)", fontsize=12)
    axes[2].set_xlabel("Layer Index (stage)", fontsize=10)
    axes[2].set_ylabel("NMI", fontsize=10)
    axes[2].grid(True, alpha=0.3)
    for model in model_names:
        df = results_df[(results_df["model_name"] == model) & (results_df["dataset_name"] == dataset_name)].sort_values(
            "stage")
        if df.empty:
            continue
        stages = df["stage"].values
        indexes = np.arange(len(stages))
        nmi = df["nmi"].values
        axes[2].plot(indexes, nmi,
                     marker=model_style[model]['marker'],
                     color=model_style[model]['color'],
                     linestyle=model_style[model]['linestyle'],
                     label=model)
    axes[2].set_xticks(common_stages)
    axes[2].set_xticklabels([int(x) for x in common_stages])
    axes[2].legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=len(model_names))

    # Adjust layout to make room for the bottom legend
    plt.tight_layout(rect=[0.05, 0.1, 0.95, 0.95])
    save_name = f"multi_model_comparison_{dataset_name}.png"
    save_both(plt, os.path.join(figure_save_path, save_name), dpi=dpi, bbox_inches='tight')
    plt.close()


def main(dataset_feature_path, model_names, dataset_names, k_NN, result_path, config):
    """Main pipeline driven by a configuration dictionary."""
    # Parse configuration
    results = []
    # Iterate over model/dataset/layer
    for model_name in tqdm(model_names, desc="Iterating over models"):
        out_indices = config.VFM_MODELS[model_name].get("out_indices", None)
        if out_indices is None:
            print(f"{model_name} 模型未指定输出层索引，请检查配置文件")
            continue
        for dataset_name in tqdm(dataset_names, desc=f"遍历{model_name}数据集", leave=False):
            for stage in out_indices:
                features, labels, n_clusters = load_layer_features(dataset_feature_path, model_name, dataset_name,
                                                                   stage)
                if features is None:
                    print(f"跳过：{model_name}-{dataset_name}-stage{stage}")
                    continue

                # Compute metrics
                pca_r3 = calculate_pca_r3(features)
                knn_acc = calculate_knn_acc(features, labels, k_NN)
                nmi = calculate_clustering_nmi(features, labels, n_clusters)

                # Store results
                results.append({
                    "model_name": model_name,
                    "dataset_name": dataset_name,
                    "stage": stage,
                    "pca_r3": round(pca_r3, 4),
                    "knn_acc": round(knn_acc, 4),
                    "nmi": round(nmi, 4)
                })

    # Save CSV
    csv_save_path = os.path.join(result_path, "layer_depth_effect_analysis.csv")
    results_df = pd.DataFrame(results)
    results_df.to_csv(csv_save_path, index=False, encoding="utf-8-sig")
    print(f"结果已保存至：{csv_save_path}")

    # 1. Plot layer curves for a single model and dataset
    for model_name in model_names:
        for dataset_name in dataset_names:
            plot_layer_curve(results_df, model_name, dataset_name, k_NN, result_path, config.DPI)

    # 2. Plot model comparison curves for one dataset
    for dataset_name in dataset_names:
        plot_model_compare_curve(results_df, dataset_name, model_names, k_NN, result_path, config.DPI)

    print(f"所有曲线图已保存至：{result_path}")


# -------------------------- Configuration parameters defined here only --------------------------
if __name__ == "__main__":
    # All configuration parameters are defined here; no globals
    config = Config()
    dataset_feature_path = config.vfm_feature_cache_dir_cls_ms
    model_names = config.VFM_MODELS.keys()
    dataset_names = config.CLS_IMAGE_NAMES
    result_path = os.path.join(config.RESULT_DIR, "results/08_Step1_layer_depth_effect_analysis")
    os.makedirs(result_path, exist_ok=True)
    k_NN = config.K_NN
    # Launch main program
    main(dataset_feature_path, model_names, dataset_names, k_NN, result_path, config)
