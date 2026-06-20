"""
Evaluation Metrics Module
Tính toán các metrics chi tiết cho việc so sánh các thuật toán
"""

import numpy as np
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class MetricsCalculator:
    """
    Tính toán các metrics chi tiết cho classification
    """
    
    def __init__(self):
        pass
    
    @staticmethod
    def _encode_labels(y_true: np.ndarray, y_pred: np.ndarray):
        classes = np.unique(np.concatenate([y_true, y_pred]))
        class_to_idx = {c: i for i, c in enumerate(classes)}
        return classes, class_to_idx

    @staticmethod
    def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Accuracy = (TP + TN) / (TP + TN + FP + FN)
        """
        return np.mean(y_true == y_pred)
    
    @staticmethod
    def precision(y_true: np.ndarray, y_pred: np.ndarray, 
                 average: str = 'weighted') -> float:
        """
        Precision = TP / (TP + FP)
        
        Args:
            average: 'micro', 'macro', 'weighted'
        """
        classes = np.unique(y_true)
        
        if len(classes) == 2 and average == 'weighted':
            # Binary case
            class_1 = classes[1]
            tp = np.sum((y_true == class_1) & (y_pred == class_1))
            fp = np.sum((y_true != class_1) & (y_pred == class_1))
            if tp + fp == 0:
                return 0.0
            return tp / (tp + fp)
        
        precisions = []
        for class_label in classes:
            tp = np.sum((y_true == class_label) & (y_pred == class_label))
            fp = np.sum((y_true != class_label) & (y_pred == class_label))
            
            if tp + fp == 0:
                precision_c = 0.0
            else:
                precision_c = tp / (tp + fp)
            precisions.append(precision_c)
        
        if average == 'macro':
            return np.mean(precisions)
        elif average == 'weighted':
            class_counts = np.array([np.sum(y_true == c) for c in classes])
            return np.average(precisions, weights=class_counts)
        elif average == 'micro':
            # Micro average = accuracy for multi-class
            return np.mean(y_true == y_pred)
        
        return np.mean(precisions)
    
    @staticmethod
    def recall(y_true: np.ndarray, y_pred: np.ndarray, 
              average: str = 'weighted') -> float:
        """
        Recall = TP / (TP + FN)
        
        Args:
            average: 'micro', 'macro', 'weighted'
        """
        classes = np.unique(y_true)
        
        recalls = []
        for class_label in classes:
            tp = np.sum((y_true == class_label) & (y_pred == class_label))
            fn = np.sum((y_true == class_label) & (y_pred != class_label))
            
            if tp + fn == 0:
                recall_c = 0.0
            else:
                recall_c = tp / (tp + fn)
            recalls.append(recall_c)
        
        if average == 'macro':
            return np.mean(recalls)
        elif average == 'weighted':
            class_counts = np.array([np.sum(y_true == c) for c in classes])
            return np.average(recalls, weights=class_counts)
        elif average == 'micro':
            # Micro average = accuracy for multi-class
            return np.mean(y_true == y_pred)
        
        return np.mean(recalls)
    
    @staticmethod
    def f1_score(y_true: np.ndarray, y_pred: np.ndarray,
                average: str = 'weighted') -> float:
        """
        F1 = 2 * (Precision * Recall) / (Precision + Recall)
        """
        precision = MetricsCalculator.precision(y_true, y_pred, average='macro')
        recall = MetricsCalculator.recall(y_true, y_pred, average='macro')
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    @staticmethod
    def confusion_matrix_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        """
        Tính confusion matrix và trả về thông tin chi tiết
        """
        classes, class_to_idx = MetricsCalculator._encode_labels(y_true, y_pred)
        cm = np.zeros((len(classes), len(classes)), dtype=int)
        for t, p in zip(y_true, y_pred):
            cm[class_to_idx[t], class_to_idx[p]] += 1
        
        result = {
            'confusion_matrix': cm,
            'classes': classes,
            'matrix_dict': {}
        }
        
        for idx, class_label in enumerate(classes):
            tp = cm[idx, idx]
            fp = np.sum(cm[:, idx]) - tp
            fn = np.sum(cm[idx, :]) - tp
            tn = np.sum(cm) - tp - fp - fn
            
            result['matrix_dict'][class_label] = {
                'TP': tp,
                'FP': fp,
                'FN': fn,
                'TN': tn
            }
        
        return result

    @staticmethod
    def roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Compute binary ROC-AUC using rank-sum / Mann–Whitney formulation."""
        y_true = np.asarray(y_true)
        y_score = np.asarray(y_score)
        pos = y_true == 1
        neg = y_true == 0
        n_pos = np.sum(pos)
        n_neg = np.sum(neg)
        if n_pos == 0 or n_neg == 0:
            return None

        order = np.argsort(y_score)
        ranks = np.empty_like(order, dtype=float)
        ranks[order] = np.arange(1, len(y_score) + 1)
        sum_pos = np.sum(ranks[pos])
        auc = (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
        return float(auc)
    
    @staticmethod
    def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           y_proba: np.ndarray = None) -> Dict:
        """
        Tính toán tất cả các metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional, cho ROC-AUC)
            
        Returns:
            Dict chứa tất cả metrics
        """
        metrics = {
            'accuracy': MetricsCalculator.accuracy(y_true, y_pred),
            'precision_macro': MetricsCalculator.precision(y_true, y_pred, average='macro'),
            'precision_weighted': MetricsCalculator.precision(y_true, y_pred, average='weighted'),
            'recall_macro': MetricsCalculator.recall(y_true, y_pred, average='macro'),
            'recall_weighted': MetricsCalculator.recall(y_true, y_pred, average='weighted'),
            'f1_macro': MetricsCalculator.f1_score(y_true, y_pred, average='macro'),
            'f1_weighted': MetricsCalculator.f1_score(y_true, y_pred, average='weighted'),
        }
        
        # Confusion matrix
        cm_dict = MetricsCalculator.confusion_matrix_dict(y_true, y_pred)
        metrics['confusion_matrix'] = cm_dict['confusion_matrix']
        metrics['confusion_matrix_dict'] = cm_dict['matrix_dict']
        
        # ROC-AUC (nếu có probability predictions)
        if y_proba is not None:
            try:
                # For binary classification
                if len(np.unique(y_true)) == 2:
                    # Use probability của positive class
                    y_proba_binary = y_proba[:, 1]
                    metrics['roc_auc'] = MetricsCalculator.roc_auc_binary(y_true, y_proba_binary)
                else:
                    # For multi-class, weighted one-vs-rest average
                    classes = np.unique(y_true)
                    aucs = []
                    weights = []
                    for idx, cls in enumerate(classes):
                        binary_true = (y_true == cls).astype(int)
                        auc = MetricsCalculator.roc_auc_binary(binary_true, y_proba[:, idx])
                        if auc is not None:
                            aucs.append(auc)
                            weights.append(np.sum(binary_true))
                    metrics['roc_auc'] = float(np.average(aucs, weights=weights)) if aucs else None
            except Exception as e:
                print(f"⚠️  Không thể tính ROC-AUC: {e}")
                metrics['roc_auc'] = None
        
        return metrics


class PerformanceComparator:
    """
    So sánh hiệu năng của multiple models
    """
    
    def __init__(self):
        self.results = {}
    
    def add_model_results(self, model_name: str, metrics: Dict):
        """
        Thêm kết quả metrics của một model
        
        Args:
            model_name: Tên model
            metrics: Dict chứa metrics
        """
        self.results[model_name] = metrics
    
    def compare_models(self) -> Dict:
        """
        So sánh các models trên các metrics chính
        
        Returns:
            Comparison summary
        """
        if not self.results:
            return {}
        
        comparison = {}
        
        # Extract key metrics
        for model_name, metrics in self.results.items():
            comparison[model_name] = {
                'Accuracy': metrics.get('accuracy', 0),
                'Precision (weighted)': metrics.get('precision_weighted', 0),
                'Recall (weighted)': metrics.get('recall_weighted', 0),
                'F1 (weighted)': metrics.get('f1_weighted', 0),
            }
            
            if metrics.get('roc_auc') is not None:
                comparison[model_name]['ROC-AUC'] = metrics['roc_auc']
        
        return comparison
    
    def get_rankings(self) -> Dict[str, Dict[str, int]]:
        """
        Xếp hạng các models trên từng metric
        
        Returns:
            Ranking cho mỗi metric
        """
        comparison = self.compare_models()
        
        if not comparison:
            return {}
        
        metrics_list = list(list(comparison.values())[0].keys())
        rankings = {metric: {} for metric in metrics_list}
        
        for metric in metrics_list:
            # Extract values for this metric
            values = [(name, results.get(metric, 0)) 
                     for name, results in comparison.items()]
            # Sort descending
            values.sort(key=lambda x: x[1], reverse=True)
            # Assign ranks
            for rank, (name, value) in enumerate(values, 1):
                rankings[metric][name] = rank
        
        return rankings
    
    def print_comparison_summary(self):
        """
        Xuất ra bảng so sánh summary
        """
        import pandas as pd
        
        comparison = self.compare_models()
        
        if not comparison:
            print("❌ Không có data để so sánh")
            return
        
        df = pd.DataFrame(comparison).T
        df = df.round(4)
        
        print("\n" + "="*80)
        print("📊 MODEL COMPARISON SUMMARY")
        print("="*80)
        print(df.to_string())
        
        # Print rankings
        print("\n" + "="*80)
        print("🏆 RANKINGS")
        print("="*80)
        
        rankings = self.get_rankings()
        for metric, rank_dict in rankings.items():
            print(f"\n{metric}:")
            for rank, (model, rank_value) in enumerate(
                sorted(rank_dict.items(), key=lambda x: x[1]), 1
            ):
                medal = ['🥇', '🥈', '🥉'][rank-1] if rank <= 3 else f'  {rank}'
                print(f"  {medal} {model}: Rank {rank_value}")
