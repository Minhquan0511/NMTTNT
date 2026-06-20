"""
Visualization and Demo Module
Trực quan hóa kết quả training, tạo demo dashboard để showcase project
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import pandas as pd
from pathlib import Path


class ResultVisualizer:
    """
    Visualize model training results và so sánh
    """
    
    def __init__(self, results_dict: Dict, figsize: Tuple[int, int] = (16, 12),
                 seeds: List[int] = None, multi_seed: bool = False):
        """
        Args:
            results_dict: Dict chứa results từ MLPipeline
            figsize: Kích thước figure
        """
        self.results_dict = results_dict
        self.figsize = figsize
        self.seeds = seeds or []
        self.multi_seed = multi_seed
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        sns.set_style("whitegrid")
        plt.rcParams['figure.facecolor'] = 'white'

    def _metric_value(self, metrics: Dict, key: str, default: float = 0.0) -> float:
        if isinstance(metrics, dict):
            return metrics.get(key, default)
        return getattr(metrics, key, default) if hasattr(metrics, key) else default

    def _metric_std(self, metrics: Dict, key: str) -> float:
        std_key = f'{key}_std'
        if isinstance(metrics, dict):
            return metrics.get(std_key, 0.0)
        return getattr(metrics, std_key, 0.0) if hasattr(metrics, std_key) else 0.0

    def _title_suffix(self) -> str:
        if self.multi_seed and self.seeds:
            return f'\n(mean ± std over {len(self.seeds)} seeds)'
        return ''
    
    def plot_accuracy_comparison(self) -> plt.Figure:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        model_names = list(self.results_dict.keys())
        train_accs = []
        test_accs = []
        test_stds = []
        train_stds = []
        
        for model_name, metrics in self.results_dict.items():
            test_accs.append(self._metric_value(metrics, 'accuracy'))
            train_accs.append(self._metric_value(metrics, 'train_accuracy', self._metric_value(metrics, 'accuracy')))
            test_stds.append(self._metric_std(metrics, 'accuracy'))
            train_stds.append(self._metric_std(metrics, 'train_accuracy'))
        
        colors_bar = self.colors[:len(model_names)]
        bars1 = axes[0].bar(
            model_names, test_accs,
            color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5,
            yerr=test_stds if self.multi_seed else None,
            capsize=6 if self.multi_seed else 0
        )
        axes[0].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
        axes[0].set_title(f'Test Accuracy Comparison{self._title_suffix()}', fontsize=14, fontweight='bold')
        axes[0].set_ylim([0, 1])
        axes[0].grid(axis='y', alpha=0.3)
        
        for idx, bar in enumerate(bars1):
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f"{height:.3f}" + (f"±{test_stds[idx]:.3f}" if self.multi_seed else ""),
                        ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        x = np.arange(len(model_names))
        width = 0.35
        
        if any(train_accs):
            bars2 = axes[1].bar(x - width/2, train_accs, width, label='Train', 
                               color='#FFD93D', alpha=0.8, edgecolor='black', linewidth=1.5,
                               yerr=train_stds if self.multi_seed else None,
                               capsize=6 if self.multi_seed else 0)
            bars3 = axes[1].bar(x + width/2, test_accs, width, label='Test', 
                               color='#6BCB77', alpha=0.8, edgecolor='black', linewidth=1.5,
                               yerr=test_stds if self.multi_seed else None,
                               capsize=6 if self.multi_seed else 0)
            
            axes[1].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
            axes[1].set_title(f'Train vs Test Accuracy{self._title_suffix()}', fontsize=14, fontweight='bold')
            axes[1].set_xticks(x)
            axes[1].set_xticklabels(model_names)
            axes[1].legend(fontsize=11)
            axes[1].set_ylim([0, 1])
            axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_metrics_heatmap(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(12, 6))
        
        metrics_data = []
        model_names = []
        
        for model_name, metrics in self.results_dict.items():
            model_names.append(model_name)
            row = []
            
            metric_keys = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted']
            
            for key in metric_keys:
                row.append(self._metric_value(metrics, key))
            
            metrics_data.append(row)
        
        df = pd.DataFrame(
            metrics_data,
            index=model_names,
            columns=['Accuracy', 'Precision', 'Recall', 'F1-Score']
        )
        
        sns.heatmap(df, annot=True, fmt='.3f', cmap='RdYlGn', 
                   vmin=0, vmax=1, cbar_kws={'label': 'Score'},
                   ax=ax, linewidths=1, linecolor='gray')
        
        ax.set_title(f'Performance Metrics Heatmap{self._title_suffix()}', fontsize=14, fontweight='bold', pad=20)
        ax.set_ylabel('Models', fontsize=12, fontweight='bold')
        ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrices(self) -> plt.Figure:
        model_names = list(self.results_dict.keys())
        n_models = len(model_names)
        
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 5))
        
        if n_models == 1:
            axes = [axes]
        
        for idx, (model_name, metrics) in enumerate(self.results_dict.items()):
            if isinstance(metrics, dict) and 'confusion_matrix' in metrics:
                cm = metrics['confusion_matrix']
            else:
                cm = getattr(metrics, 'confusion_matrix', None)
            
            if cm is not None:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                           ax=axes[idx], cbar_kws={'label': 'Count'},
                           linewidths=1, linecolor='gray')
                axes[idx].set_title(f'{model_name}\nConfusion Matrix', 
                                   fontsize=12, fontweight='bold')
                axes[idx].set_ylabel('Actual', fontsize=11, fontweight='bold')
                axes[idx].set_xlabel('Predicted', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        return fig
    
    def plot_training_time_comparison(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        model_names = []
        train_times = []
        test_times = []
        train_stds = []
        test_stds = []
        
        for model_name, metrics in self.results_dict.items():
            model_names.append(model_name)
            train_times.append(self._metric_value(metrics, 'train_time'))
            test_times.append(self._metric_value(metrics, 'test_time'))
            train_stds.append(self._metric_std(metrics, 'train_time'))
            test_stds.append(self._metric_std(metrics, 'test_time'))
        
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, train_times, width, label='Training Time',
                  color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=1.5,
                  yerr=train_stds if self.multi_seed else None,
                  capsize=6 if self.multi_seed else 0)
        bars2 = ax.bar(x + width/2, test_times, width, label='Test Time',
                  color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.5,
                  yerr=test_stds if self.multi_seed else None,
                  capsize=6 if self.multi_seed else 0)
        
        ax.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
        ax.set_title(f'Computation Time Comparison{self._title_suffix()}', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        # Add value labels
        for bars, stds in [(bars1, train_stds), (bars2, test_stds)]:
            for idx, bar in enumerate(bars):
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f"{height:.3f}s" + (f"±{stds[idx]:.3f}" if self.multi_seed else ""),
                           ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        return fig
    
    def plot_f1_score_comparison(self) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(10, 6))
        
        model_names = []
        f1_scores = []
        f1_stds = []
        
        for model_name, metrics in self.results_dict.items():
            model_names.append(model_name)
            f1 = self._metric_value(metrics, 'f1_weighted', self._metric_value(metrics, 'f1', 0))
            f1_scores.append(f1)
            f1_stds.append(self._metric_std(metrics, 'f1_weighted'))
        
        colors_bar = self.colors[:len(model_names)]
        bars = ax.barh(model_names, f1_scores, color=colors_bar, alpha=0.8, 
                  edgecolor='black', linewidth=1.5,
                  xerr=f1_stds if self.multi_seed else None,
                  capsize=6 if self.multi_seed else 0)
        
        ax.set_xlabel('F1-Score', fontsize=12, fontweight='bold')
        ax.set_title(f'F1-Score Comparison{self._title_suffix()}', fontsize=14, fontweight='bold')
        ax.set_xlim([0, 1])
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for idx, bar in enumerate(bars):
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2.,
                   f"{width:.3f}" + (f"±{f1_stds[idx]:.3f}" if self.multi_seed else ""),
                   ha='left', va='center', fontweight='bold', fontsize=11, 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        
        plt.tight_layout()
        return fig
    
    def create_summary_dashboard(self, save_path: str = None) -> plt.Figure:
        """
        Tạo dashboard tổng hợp tất cả metrics
        
        Args:
            save_path: Đường dẫn lưu file (optional)
            
        Returns:
            Figure object
        """
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        fig.suptitle(
            'Classification Models Comparison Dashboard' + self._title_suffix(),
            fontsize=18, fontweight='bold', y=0.98
        )
        
        ax1 = fig.add_subplot(gs[0, 0])
        model_names = list(self.results_dict.keys())
        test_accs = []
        test_acc_stds = []
        for model_name, metrics in self.results_dict.items():
            test_accs.append(self._metric_value(metrics, 'accuracy'))
            test_acc_stds.append(self._metric_std(metrics, 'accuracy'))
        
        colors_bar = self.colors[:len(model_names)]
        bars = ax1.bar(model_names, test_accs, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5,
                       yerr=test_acc_stds if self.multi_seed else None,
                       capsize=6 if self.multi_seed else 0)
        ax1.set_ylabel('Accuracy', fontweight='bold')
        ax1.set_title('📊 Test Accuracy', fontweight='bold')
        ax1.set_ylim([0, 1])
        ax1.grid(axis='y', alpha=0.3)
        for idx, bar in enumerate(bars):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                f"{height:.3f}" + (f"±{test_acc_stds[idx]:.3f}" if self.multi_seed else ""),
                ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        ax2 = fig.add_subplot(gs[0, 1])
        f1_scores = []
        f1_stds = []
        for model_name, metrics in self.results_dict.items():
            f1 = self._metric_value(metrics, 'f1_weighted')
            f1_scores.append(f1)
            f1_stds.append(self._metric_std(metrics, 'f1_weighted'))
        
        bars = ax2.bar(model_names, f1_scores, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5,
                       yerr=f1_stds if self.multi_seed else None,
                       capsize=6 if self.multi_seed else 0)
        ax2.set_ylabel('F1-Score', fontweight='bold')
        ax2.set_title('F1-Score (Weighted)', fontweight='bold')
        ax2.set_ylim([0, 1])
        ax2.grid(axis='y', alpha=0.3)
        for idx, bar in enumerate(bars):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                f"{height:.3f}" + (f"±{f1_stds[idx]:.3f}" if self.multi_seed else ""),
                ha='center', va='bottom', fontweight='bold', fontsize=9)
        
        ax3 = fig.add_subplot(gs[1, :])
        precisions = []
        recalls = []
        precision_stds = []
        recall_stds = []
        for model_name, metrics in self.results_dict.items():
            precisions.append(self._metric_value(metrics, 'precision_weighted'))
            recalls.append(self._metric_value(metrics, 'recall_weighted'))
            precision_stds.append(self._metric_std(metrics, 'precision_weighted'))
            recall_stds.append(self._metric_std(metrics, 'recall_weighted'))
        
        x = np.arange(len(model_names))
        width = 0.35
        bars1 = ax3.bar(x - width/2, precisions, width, label='Precision', 
                   color='#FFD93D', alpha=0.8, edgecolor='black', linewidth=1.5,
                   yerr=precision_stds if self.multi_seed else None,
                   capsize=6 if self.multi_seed else 0)
        bars2 = ax3.bar(x + width/2, recalls, width, label='Recall',
                   color='#6BCB77', alpha=0.8, edgecolor='black', linewidth=1.5,
                   yerr=recall_stds if self.multi_seed else None,
                   capsize=6 if self.multi_seed else 0)
        
        ax3.set_ylabel('Score', fontweight='bold')
        ax3.set_title('Precision & Recall', fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_names)
        ax3.legend()
        ax3.set_ylim([0, 1])
        ax3.grid(axis='y', alpha=0.3)
        
        ax4 = fig.add_subplot(gs[2, 0])
        train_times = []
        train_time_stds = []
        for model_name, metrics in self.results_dict.items():
            train_times.append(self._metric_value(metrics, 'train_time'))
            train_time_stds.append(self._metric_std(metrics, 'train_time'))
        
        bars = ax4.barh(model_names, train_times, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=1.5,
                        xerr=train_time_stds if self.multi_seed else None,
                        capsize=6 if self.multi_seed else 0)
        ax4.set_xlabel('Time (s)', fontweight='bold')
        ax4.set_title('Training Time', fontweight='bold')
        ax4.grid(axis='x', alpha=0.3)
        
        ax5 = fig.add_subplot(gs[2, 1])
        ax5.axis('off')
        
        summary_text = "KEY INSIGHTS:\n\n"
        
        best_accuracy = max(test_accs)
        best_model = model_names[test_accs.index(best_accuracy)]
        best_accuracy_std = test_acc_stds[test_accs.index(best_accuracy)] if self.multi_seed else 0.0
        summary_text += f"✓ Best Accuracy: {best_model} ({best_accuracy:.3f}"
        if self.multi_seed:
            summary_text += f"±{best_accuracy_std:.3f}"
        summary_text += ")\n\n"
        
        best_f1 = max(f1_scores)
        best_f1_model = model_names[f1_scores.index(best_f1)]
        best_f1_std = f1_stds[f1_scores.index(best_f1)] if self.multi_seed else 0.0
        summary_text += f"✓ Best F1-Score: {best_f1_model} ({best_f1:.3f}"
        if self.multi_seed:
            summary_text += f"±{best_f1_std:.3f}"
        summary_text += ")\n\n"
        
        fastest_idx = train_times.index(min(train_times))
        summary_text += f"✓ Fastest: {model_names[fastest_idx]} ({train_times[fastest_idx]:.3f}s"
        if self.multi_seed:
            summary_text += f"±{train_time_stds[fastest_idx]:.3f}"
        summary_text += ")\n\n"
        
        summary_text += f"✓ Models Compared: {len(model_names)}\n"
        if self.multi_seed and self.seeds:
            summary_text += f"✓ Seeds used: {self.seeds}\n"
        summary_text += f"✓ Total Training Time: {sum(train_times):.3f}s"
        
        ax5.text(0.1, 0.5, summary_text, fontsize=11, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Dashboard saved to {save_path}")
        
        return fig
    
    def save_all_plots(self, output_dir: str = 'results/plots'):
        """
        Lưu tất cả visualizations vào thư mục
        
        Args:
            output_dir: Thư mục output
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        fig = self.plot_accuracy_comparison()
        fig.savefig(f"{output_dir}/01_accuracy_comparison.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        fig = self.plot_metrics_heatmap()
        fig.savefig(f"{output_dir}/02_metrics_heatmap.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        if not self.multi_seed:
            fig = self.plot_confusion_matrices()
            fig.savefig(f"{output_dir}/03_confusion_matrices.png", dpi=150, bbox_inches='tight')
            plt.close(fig)
        
        fig = self.plot_training_time_comparison()
        fig.savefig(f"{output_dir}/04_training_time.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        fig = self.plot_f1_score_comparison()
        fig.savefig(f"{output_dir}/05_f1_score.png", dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        fig = self.create_summary_dashboard(f"{output_dir}/06_summary_dashboard.png")
        plt.close(fig)
        
        print(f"All plots saved to {output_dir}/")


class DemoPresenter:
    """
    Present/demo the project kết quả cho stakeholders
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def print_project_header():
        header = """
╔════════════════════════════════════════════════════════════════════════════════╗
║                                                                                ║
║          MACHINE LEARNING ALGORITHMS COMPARISON PROJECT                        ║
║                    Image Classification on Animal Dataset                      ║
║                                                                                ║
║  Implemented from Scratch:                                                     ║
║    • KNN (K-Nearest Neighbors)                                                 ║
║    • Softmax Regression                                                        ║
║    • Naive Bayes (Gaussian Naive Bayes Classifier)                             ║
║                                                                                ║
║  Key Features:                                                                 ║
║    Algorithms implemented without scikit-learn                                 ║
║    Comprehensive image preprocessing pipeline                                   ║
║    Multiple evaluation metrics                                                  ║
║    Stability analysis across random seeds                                       ║
║    Performance visualization and comparison                                     ║
║                                                                                ║
╚════════════════════════════════════════════════════════════════════════════════╝
        """
        print(header)
    
    @staticmethod
    def print_dataset_info(X_train, y_train, X_test, y_test, 
                          image_size=(64, 64), classes=None):
        print("\n" + "="*80)
        print("DATASET INFORMATION")
        print("="*80)
        
        print(f"\nImage Size: {image_size}")
        print(f"Total Features: {X_train.shape[1]} (flattened from {image_size[0]}x{image_size[1]} pixels)")
        
        print(f"\nData Split:")
        print(f"Training Samples: {len(X_train)} ({len(X_train)/(len(X_train)+len(X_test))*100:.1f}%)")
        print(f"Test Samples: {len(X_test)} ({len(X_test)/(len(X_train)+len(X_test))*100:.1f}%)")
        print(f"Total Samples: {len(X_train) + len(X_test)}")
        
        if classes is not None:
            print(f"\nClasses ({len(classes)} total):")
            for cls in classes:
                count_train = np.sum(y_train == cls)
                count_test = np.sum(y_test == cls)
                print(f"Class {cls}: {count_train} train, {count_test} test")
        
        print(f"\nData Statistics:")
        print(f"Min value: {X_train.min():.4f}")
        print(f"Max value: {X_train.max():.4f}")
        print(f"Mean value: {X_train.mean():.4f}")
        print(f"Std value: {X_train.std():.4f}")
    
    @staticmethod
    def print_model_comparison_summary(comparator):
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        
        if hasattr(comparator, 'results'):
            comparator.print_comparison_summary()
    
    @staticmethod
    def print_recommendations():
        print("\n" + "="*80)
        print("RECOMMENDATIONS & INSIGHTS")
        print("="*80)
        
        recommendations = """
KNN Strengths:
  - Simple và dễ hiểu
  - Không cần training phase
  - Hiệu quả tốt cho non-linear data
    Weakness: Chậm khi predict (cần so sánh với tất cả training data)

Softmax Regression Strengths:
  - Nhanh chóng trong training và prediction
  - Tốt cho linearly separable data
    Weakness: Chỉ hoạt động tốt với separable data

Workflow Suggestions:
    1. Nếu speed quan trọng → chọn PLA hoặc KNN
    2. Nếu accuracy quan trọng → thử KNN trước, sau đó tune k
    3. Nếu interpretability quan trọng → chọn PLA
    4. Cho production → ưu tiên model đơn giản, dễ giải thích
        """
        print(recommendations)
    
    @staticmethod
    def create_results_summary_file(results_comparator, output_path: str = 'results/summary.txt'):
        """Tạo file summary text của results"""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("MACHINE LEARNING ALGORITHMS COMPARISON - RESULTS SUMMARY\n")
            f.write("="*80 + "\n\n")
            
            if hasattr(results_comparator, 'results'):
                for model_name, metrics in results_comparator.results.items():
                    f.write(f"\n{model_name}:\n")
                    f.write("-" * 40 + "\n")
                    
                    for metric_name, value in metrics.items():
                        if metric_name != 'confusion_matrix':
                            if isinstance(value, float):
                                f.write(f"  {metric_name}: {value:.4f}\n")
                            else:
                                f.write(f"  {metric_name}: {value}\n")
        
        print(f"Summary file saved to {output_path}")
