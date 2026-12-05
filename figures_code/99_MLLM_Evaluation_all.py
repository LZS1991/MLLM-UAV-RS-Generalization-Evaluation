# -*- coding: utf-8 -*-
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
from result_saver import save_both
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import pandas as pd
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

from utils.downstream_tools import evaluate_classification_features, evaluate_detection_features, evaluate_segmentation_features
from utils.palette import get_cmap

class MultiTaskFeatureEvaluator:
    """Evaluate the multi-task adaptability of multimodal model features."""
    
    def __init__(self, model_name):
        self.model_name = model_name
        self.results = {
            'classification': {},
            'detection': {},
            'segmentation': {}
        }
    
    def evaluate_all_tasks(self, classification_data, detection_data, segmentation_data):
        """Run evaluation for all tasks."""
        
        # 1. Classification evaluation
        if classification_data:
            F_pca_cls, labels_cls = classification_data
            self.results['classification'] = evaluate_classification_features(
                F_pca_cls, labels_cls, k_dimensions=64
            )
        
        # 2. Detection evaluation
        if detection_data:
            F_pca_det, bboxes, obj_labels, img_ids = detection_data
            self.results['detection'] = evaluate_detection_features(
                F_pca_det, bboxes, obj_labels, img_ids, k_dimensions=50
            )
        
        # 3. Segmentation evaluation
        if segmentation_data:
            F_dense_pca, gt_seg, image = segmentation_data
            self.results['segmentation'] = evaluate_segmentation_features(
                F_dense_pca, gt_seg, image, n_segments=100, k_dimensions=20
            )
        
        return self.results
    
    def generate_summary_report(self):
        """Generate an evaluation report."""
        
        report = f"""
        ============================================
        模型特征多任务适配性评估报告
        模型: {self.model_name}
        评估时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
        ============================================
        
        【分类任务评估】
        """
        
        if self.results['classification']:
            cls = self.results['classification']
            report += f"""
            样本数量: {cls.get('n_samples', 'N/A')}
            类别数量: {cls.get('n_classes', 'N/A')}
            判别力得分: {cls.get('discrimination_score', 0):.3f}
            SVM分类准确率: {cls.get('svm_accuracy', 0):.3f}
            KNN分类准确率: {cls.get('knn_accuracy', 0):.3f}
            谱分离度: {cls.get('spectral_separation', 0):.3f}
            """
        
        report += """
        Detection evaluation
        """
        
        if self.results['detection']:
            det = self.results['detection']
            report += f"""
            前景样本数: {det.get('n_foreground_samples', 'N/A')}
            背景样本数: {det.get('n_background_samples', 'N/A')}
            目标-背景分离距离: {det.get('foreground_background_distance', 'N/A'):.3f}
            轮廓系数: {det.get('silhouette_score', 0):.3f}
            前景判别力得分: {det.get('fg_discrimination_score', 0):.3f}
            空间上下文得分: {det.get('spatial_context_score', 0):.3f}
            """
        
        report += """
        Segmentation evaluation
        """
        
        if self.results['segmentation']:
            seg = self.results['segmentation']
            report += f"""
            超像素内部方差: {seg.get('avg_superpixel_variance', 0):.3f}
            边界差异度: {seg.get('avg_boundary_difference', 0):.3f}
            边界对比度: {seg.get('boundary_contrast_ratio', 0):.3f}
            调整兰德指数: {seg.get('adjusted_rand_index', 0):.3f}
            边界检测F1分数: {seg.get('boundary_f1_score', 0):.3f}
            空间平滑性: {seg.get('avg_spatial_smoothness', 0):.3f}
            """
        
        # Compute aggregate score
        composite_score = self._compute_composite_score()
        report += f"""
        ============================================
        综合适配性得分: {composite_score:.3f}/1.0
        评估结论: {self._get_conclusion(composite_score)}
        ============================================
        """
        
        return report
    
    def _compute_composite_score(self):
        """Compute the aggregate adaptability score."""
        
        scores = []
        weights = {'classification': 0.4, 'detection': 0.3, 'segmentation': 0.3}
        
        # Classification score
        if self.results['classification']:
            cls = self.results['classification']
            # Normalized discriminability score (ideal value 10)
            disc_score = min(cls.get('discrimination_score', 0) / 10, 1.0)
            # Classification accuracy
            acc_score = cls.get('svm_accuracy', 0)
            cls_composite = 0.6 * disc_score + 0.4 * acc_score
            scores.append(cls_composite * weights['classification'])
        
        # Detection score
        if self.results['detection']:
            det = self.results['detection']
            # Normalized silhouette (ideal value 1)
            sil_score = max(min(det.get('silhouette_score', 0), 1.0), 0)
            # Foreground discriminability (ideal value 5)
            fg_score = min(det.get('fg_discrimination_score', 0) / 5, 1.0)
            det_composite = 0.5 * sil_score + 0.5 * fg_score
            scores.append(det_composite * weights['detection'])
        
        # Segmentation score
        if self.results['segmentation']:
            seg = self.results['segmentation']
            # Normalized ARI (ideal value 1)
            ari_score = max(min(seg.get('adjusted_rand_index', 0), 1.0), 0)
            # Boundary F1 score
            f1_score = seg.get('boundary_f1_score', 0)
            seg_composite = 0.6 * ari_score + 0.4 * f1_score
            scores.append(seg_composite * weights['segmentation'])
        
        return sum(scores) if scores else 0
    
    def _get_conclusion(self, score):
        """Derive a conclusion from the scores."""
        if score >= 0.8:
            return "Strong multi-task performance; recommended"
        elif score >= 0.6:
            return "Good multi-task performance; usable"
        elif score >= 0.4:
            return "Moderate multi-task performance; select by task"
        else:
            return "Poor multi-task performance; consider another model or retraining"
    
    def visualize_results(self):
        """Visualize evaluation results."""
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'模型特征多任务评估: {self.model_name}', fontsize=16)
        
        # 1. Classification visualization (class-center distribution)
        if self.results['classification']:
            ax1 = axes[0, 0]
            # Raw features are needed here for visualization
            # self._plot_class_centers(ax1)
            ax1.set_title('Classification: class distribution')
            ax1.set_xlabel('PCA Component 1')
            ax1.set_ylabel('PCA Component 2')
        
        # 2. Detection visualization (foreground-background separation)
        ax2 = axes[0, 1]
        det_scores = [
            self.results['detection'].get('silhouette_score', 0),
            self.results['detection'].get('fg_discrimination_score', 0),
            self.results['detection'].get('spatial_context_score', 0)
        ]
        det_labels = ['Silhouette score', 'Foreground discriminability', 'Spatial context']
        ax2.bar(det_labels, det_scores)
        ax2.set_title('Detection metrics')
        ax2.set_ylim(0, 1)
        
        # 3. Segmentation visualization
        ax3 = axes[0, 2]
        seg_scores = [
            self.results['segmentation'].get('adjusted_rand_index', 0),
            self.results['segmentation'].get('boundary_f1_score', 0),
            self.results['segmentation'].get('avg_spatial_smoothness', 0)
        ]
        seg_labels = ['Adjusted Rand index', 'Boundary F1 score', 'Spatial smoothness']
        ax3.bar(seg_labels, seg_scores)
        ax3.set_title('Segmentation metrics')
        ax3.set_ylim(0, 1)
        
        # 4. Aggregate radar chart
        ax4 = axes[1, 0]
        self._plot_radar_chart(ax4)
        
        # 5. Task-adaptability heatmap
        ax5 = axes[1, 1]
        task_metrics = pd.DataFrame({
            'Classification': [
                self.results['classification'].get('discrimination_score', 0),
                self.results['classification'].get('svm_accuracy', 0)
            ],
            'Detection': [
                self.results['detection'].get('silhouette_score', 0),
                self.results['detection'].get('fg_discrimination_score', 0)
            ],
            'Segmentation': [
                self.results['segmentation'].get('adjusted_rand_index', 0),
                self.results['segmentation'].get('boundary_f1_score', 0)
            ]
        }, index=['Discriminability', 'Accuracy'])
        
        sns.heatmap(task_metrics, annot=True, fmt='.2f', cmap=get_cmap('sequential_pos'), ax=ax5)
        ax5.set_title('Task adaptability heatmap')
        
        # 6. Aggregate score
        ax6 = axes[1, 2]
        composite_score = self._compute_composite_score()
        ax6.text(0.5, 0.5, f'综合得分\n{composite_score:.3f}', 
                ha='center', va='center', fontsize=24)
        ax6.set_title('Overall evaluation')
        ax6.axis('off')
        
        plt.tight_layout()
        save_both(plt, f'{self.model_name}_evaluation.png', dpi=600, bbox_inches='tight')
        plt.show()


# Usage
def main():
    """Example main function"""
    
    # Assumes data is prepared
    # 1. Classification data
    F_pca_cls = np.random.randn(1000, 64)  # 1000个样本，64维PCA
    labels_cls = np.random.randint(0, 10, 1000)  # 10个类别
    
    # 2. Detection data
    F_pca_det = np.random.randn(500, 50)  # 500个patch
    bboxes = np.random.rand(500, 4) * 640  # 随机bbox
    obj_labels = np.random.randint(-1, 8, 500)  # -1表示背景，0-7表示目标类别
    img_ids = np.random.randint(0, 50, 500)  # 50张图像
    
    # 3. Segmentation data
    H, W = 256, 256
    F_dense_pca = np.random.randn(H, W, 20)  # 密集特征图
    gt_seg = np.random.randint(0, 5, (H, W))  # 5个类别
    image = np.random.rand(H, W, 3)  # 随机图像
    
    # Create estimator
    evaluator = MultiTaskFeatureEvaluator("GeoChat-Model")
    
    # Run evaluation
    results = evaluator.evaluate_all_tasks(
        classification_data=(F_pca_cls, labels_cls),
        detection_data=(F_pca_det, bboxes, obj_labels, img_ids),
        segmentation_data=(F_dense_pca, gt_seg, image)
    )
    
    # Generate report
    report = evaluator.generate_summary_report()
    print(report)
    
    # Visualize results
    evaluator.visualize_results()
    
    return results


if __name__ == "__main__":
    results = main()




# # Single model
# evaluator = MultiTaskFeatureEvaluator("Your-Model-Name")
# results = evaluator.evaluate_all_tasks(classification_data, detection_data, segmentation_data)

# # Batch comparison across models
# all_results = {}
# for model_name in model_names:
#     evaluator = MultiTaskFeatureEvaluator(model_name)
#     results = evaluator.evaluate_all_tasks(...)
#     all_results[model_name] = results

# df_comparison = compare_multiple_models(all_results)
