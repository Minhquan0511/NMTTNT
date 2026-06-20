"""
Main Training and Comparison Pipeline
Quản lý toàn bộ quy trình training, evaluation, và so sánh các thuật toán
"""

import numpy as np
import time
from typing import Dict, Tuple, List
from dataclasses import dataclass
from datetime import datetime
import json

from .algorithms.knn import KNNClassifier
from .algorithms.softmax_regression import SoftmaxRegressionClassifier
from .algorithms.naive_bayes import GaussianNaiveBayesClassifier
from .evaluation.metrics import MetricsCalculator, PerformanceComparator
from .preprocessing.image_processor import ImageProcessor


@dataclass
class TrainingResult:
    """Lưu kết quả training của một model"""
    model_name: str
    train_time: float
    test_time: float
    metrics: Dict
    model: object
    seed: int
    timestamp: str


class MLPipeline:
    """
    Pipeline để train, evaluate, và so sánh multiple classification models
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Args:
            random_seed: Random seed cho reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.results = []
        self.comparator = PerformanceComparator()
        
    def create_models(self, hyperparams: Dict) -> Dict:
        """
        Tạo các model instances với hyperparameters
        
        Args:
            hyperparams: Dict chứa hyperparams cho mỗi model
            
        Returns:
            Dict {model_name: model_instance}
        """
        softmax_params = hyperparams.get('Softmax Regression', hyperparams.get('PLA', {}))

        models = {
            'KNN': KNNClassifier(
                k=hyperparams['KNN'].get('k', 5),
                metric=hyperparams['KNN'].get('distance_metric', 'euclidean')
            ),
            'Softmax Regression': SoftmaxRegressionClassifier(
                learning_rate=softmax_params.get('learning_rate', 0.01),
                max_iterations=softmax_params.get('max_iterations', 1000),
                convergence_threshold=softmax_params.get('convergence_threshold', 1e-5),
                random_seed=self.random_seed
            ),
            'Gaussian Naive Bayes': GaussianNaiveBayesClassifier(
                smoothing=hyperparams['Naive Bayes'].get('smoothing', 1e-9)
            )
        }
        
        return models
    
    def train_and_evaluate_model(self, model: object, model_name: str,
                                 X_train: np.ndarray, y_train: np.ndarray,
                                 X_test: np.ndarray, y_test: np.ndarray,
                                 X_val: np.ndarray = None, y_val: np.ndarray = None) -> TrainingResult:
        """
        Train một model và evaluates nó
        
        Args:
            model: Model instance
            model_name: Tên model
            X_train, y_train: Training data
            X_test, y_test: Test data
            X_val, y_val: Validation data (optional)
            
        Returns:
            TrainingResult object
        """
        print(f"\n{'='*60}")
        print(f"Training {model_name}")
        print(f"{'='*60}")
        print(f"Training set size: {len(X_train)}")
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start_time
        print(f"Training time: {train_time:.6f}s")
        print(f"\nMaking predictions on test set...")
        start_time = time.perf_counter()
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        test_time = time.perf_counter() - start_time
        print(f"Prediction time: {test_time:.6f}s")
        y_proba_train = None
        y_proba_test = None
        try:
            y_proba_train = model.predict_proba(X_train)
            y_proba_test = model.predict_proba(X_test)
        except Exception as e:
            print(f"Không thể lấy probabilities: {e}")

        print(f"\nEvaluating on training set...")
        metrics_train = MetricsCalculator.compute_all_metrics(
            y_train, y_pred_train, y_proba_train
        )
        print(f"   Accuracy: {metrics_train['accuracy']:.4f}")
        print(f"   F1 (weighted): {metrics_train['f1_weighted']:.4f}")
        
        print(f"\nEvaluating on test set...")
        metrics_test = MetricsCalculator.compute_all_metrics(
            y_test, y_pred_test, y_proba_test
        )
        print(f"   Accuracy: {metrics_test['accuracy']:.4f}")
        print(f"   Precision (weighted): {metrics_test['precision_weighted']:.4f}")
        print(f"   Recall (weighted): {metrics_test['recall_weighted']:.4f}")
        print(f"   F1 (weighted): {metrics_test['f1_weighted']:.4f}")
        
        if metrics_test.get('roc_auc') is not None:
            print(f"   ROC-AUC: {metrics_test['roc_auc']:.4f}")

        metrics_test['train_time'] = float(train_time)
        metrics_test['test_time'] = float(test_time)
        
        if X_val is not None:
            print(f"\nEvaluating on validation set...")
            y_pred_val = model.predict(X_val)
            y_proba_val = None
            try:
                y_proba_val = model.predict_proba(X_val)
            except:
                pass
            
            metrics_val = MetricsCalculator.compute_all_metrics(
                y_val, y_pred_val, y_proba_val
            )
            print(f"   Accuracy: {metrics_val['accuracy']:.4f}")
            
            metrics_test['val_accuracy'] = metrics_val['accuracy']
            metrics_test['val_f1'] = metrics_val['f1_weighted']

        train_acc = metrics_train['accuracy']
        test_acc = metrics_test['accuracy']
        diff = train_acc - test_acc
        
        print(f"\nOverfitting Analysis:")
        print(f"Train accuracy: {train_acc:.4f}")
        print(f"Test accuracy: {test_acc:.4f}")
        print(f"Difference: {diff:.4f}")
        
        if diff > 0.15:
            print(f"Có dấu hiệu overfitting!")
        elif diff < -0.05:
            print(f"Test accuracy cao hơn train (unusual)")
        else:
            print(f"Bình thường")

        result = TrainingResult(
            model_name=model_name,
            train_time=train_time,
            test_time=test_time,
            metrics=metrics_test,
            model=model,
            seed=self.random_seed,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )
        
        self.results.append(result)
        self.comparator.add_model_results(model_name, metrics_test)
        
        return result
    
    def train_all_models(self, models: Dict,
                        X_train: np.ndarray, y_train: np.ndarray,
                        X_test: np.ndarray, y_test: np.ndarray,
                        X_val: np.ndarray = None, y_val: np.ndarray = None) -> List[TrainingResult]:
        """
        Train tất cả các models
        
        Args:
            models: Dict {model_name: model_instance}
            X_train, y_train: Training data
            X_test, y_test: Test data
            X_val, y_val: Validation data (optional)
            
        Returns:
            List of TrainingResult objects
        """
        print(f"\n{'='*80}")
        print(f"TRAINING ALL MODELS")
        print(f"Random Seed: {self.random_seed}")
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        print(f"{'='*80}")
        
        results = []
        start_total = time.perf_counter()
        
        for model_name, model in models.items():
            result = self.train_and_evaluate_model(
                model, model_name,
                X_train, y_train,
                X_test, y_test,
                X_val, y_val
            )
            results.append(result)
        
        total_time = time.perf_counter() - start_total
        print(f"\n{'='*80}")
        print(f"All models trained in {total_time:.6f}s")
        print(f"{'='*80}")
        
        return results
    
    def print_comparison_report(self):
        """
        Xuất ra báo cáo so sánh chi tiết
        """
        print(f"\n{'='*80}")
        print(f"DETAILED COMPARISON REPORT")
        print(f"{'='*80}")
        
        self.comparator.print_comparison_summary()
        
        print(f"\n{'='*80}")
        print(f"DETAILED METRICS PER MODEL")
        print(f"{'='*80}")
        
        for result in self.results:
            print(f"\n{'─'*80}")
            print(f"Model: {result.model_name}")
            print(f"Timestamp: {result.timestamp}")
            print(f"Train time: {result.train_time:.4f}s | Test time: {result.test_time:.4f}s")
            print(f"{'─'*80}")
            
            metrics = result.metrics
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"Precision (macro): {metrics['precision_macro']:.4f}")
            print(f"Precision (weighted): {metrics['precision_weighted']:.4f}")
            print(f"Recall (macro): {metrics['recall_macro']:.4f}")
            print(f"Recall (weighted): {metrics['recall_weighted']:.4f}")
            print(f"F1 (macro): {metrics['f1_macro']:.4f}")
            print(f"F1 (weighted): {metrics['f1_weighted']:.4f}")
            
            if metrics.get('roc_auc') is not None:
                print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
            
            if metrics.get('val_accuracy') is not None:
                print(f"Validation Accuracy: {metrics['val_accuracy']:.4f}")
            
            print(f"\nConfusion Matrix:")
            print(metrics['confusion_matrix'])
    
    def save_results(self, output_path: str):
        """
        Lưu kết quả comparison vào file
        
        Args:
            output_path: Đường dẫn file output
        """
        results_data = {
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'random_seed': self.random_seed,
            'models': {}
        }
        
        for result in self.results:
            metrics_copy = result.metrics.copy()
            metrics_copy.pop('confusion_matrix', None)
            metrics_copy.pop('confusion_matrix_dict', None)
            
            results_data['models'][result.model_name] = {
                'train_time': result.train_time,
                'test_time': result.test_time,
                'metrics': metrics_copy,
                'seed': result.seed,
                'timestamp': result.timestamp
            }
        
        with open(output_path, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        print(f"\nResults saved to {output_path}")


class SeedExperiment:
    """
    Chạy các experiments với multiple seeds để kiểm tra reproducibility
    và stability của các models
    """
    
    def __init__(self, seeds: List[int]):
        """
        Args:
            seeds: List của random seeds
        """
        self.seeds = seeds
        self.all_results = {}
    
    def run_experiments(self, hyperparams: Dict,
                       X: np.ndarray, y: np.ndarray,
                       data_split_info: Dict) -> Dict:
        """
        Chạy experiments với multiple seeds
        
        Args:
            hyperparams: Hyperparameters cho các models
            X: Features
            y: Labels
            data_split_info: Dict chứa split information
            
        Returns:
            Dict chứa tất cả results
        """
        print(f"\n{'='*100}")
        print(f"SEED EXPERIMENT - Testing {len(self.seeds)} random seeds")
        print(f"Seeds: {self.seeds}")
        print(f"{'='*100}")
        
        for seed in self.seeds:
            print(f"\n{'='*100}")
            print(f"Running with seed: {seed}")
            print(f"{'='*100}")

            pipeline = MLPipeline(random_seed=seed)
            models = pipeline.create_models(hyperparams)

            if X is not None and y is not None:
                processor = ImageProcessor(
                    image_size=data_split_info.get('image_size', (64, 64)),
                    random_seed=seed
                )
                split_data = processor.split_dataset(
                    X, y,
                    train_size=data_split_info.get('train_size', 0.7),
                    validation_split=data_split_info.get('validation_split', 0.2)
                )
                X_train, X_test, scaler = processor.standardize_features(
                    split_data['X_train'],
                    split_data['X_test']
                )
                X_val = scaler.transform(split_data['X_val']) if split_data.get('X_val') is not None else None

                pca_components = data_split_info.get('pca_components')
                if pca_components:
                    X_train, X_test, reducer = processor.reduce_dimensionality(
                        X_train,
                        X_test,
                        n_components=pca_components
                    )
                    X_val = reducer.transform(X_val) if X_val is not None else None

                y_train = split_data['y_train']
                y_test = split_data['y_test']
                y_val = split_data.get('y_val')
            else:
                X_train = data_split_info['X_train']
                y_train = data_split_info['y_train']
                X_test = data_split_info['X_test']
                y_test = data_split_info['y_test']
                X_val = data_split_info.get('X_val')
                y_val = data_split_info.get('y_val')

            results = pipeline.train_all_models(
                models, X_train, y_train, X_test, y_test, X_val, y_val
            )

            self.all_results[seed] = {
                'pipeline': pipeline,
                'results': results,
                'comparator': pipeline.comparator
            }
        
        return self.all_results

    def get_average_results(self) -> List[TrainingResult]:
        """
        Tính kết quả trung bình qua nhiều seeds.

        Returns:
            List các TrainingResult với mean/std của các metric số.
        """
        if not self.all_results:
            return []

        model_names = [result.model_name for result in self.all_results[self.seeds[0]]['results']]
        averaged_results = []

        for model_name in model_names:
            seed_results = []
            for result_dict in self.all_results.values():
                matched_result = next(result for result in result_dict['results'] if result.model_name == model_name)
                seed_results.append(matched_result)

            averaged_metrics = {}
            metric_keys = set().union(*(result.metrics.keys() for result in seed_results))

            for metric_key in metric_keys:
                numeric_values = []
                for result in seed_results:
                    value = result.metrics.get(metric_key)
                    if isinstance(value, (int, float, np.integer, np.floating)):
                        numeric_values.append(float(value))

                if numeric_values:
                    averaged_metrics[metric_key] = float(np.mean(numeric_values))
                    averaged_metrics[f'{metric_key}_std'] = float(np.std(numeric_values))

            train_times = [result.train_time for result in seed_results]
            test_times = [result.test_time for result in seed_results]

            averaged_metrics['train_time'] = float(np.mean(train_times))
            averaged_metrics['train_time_std'] = float(np.std(train_times))
            averaged_metrics['test_time'] = float(np.mean(test_times))
            averaged_metrics['test_time_std'] = float(np.std(test_times))

            averaged_results.append(TrainingResult(
                model_name=model_name,
                train_time=averaged_metrics['train_time'],
                test_time=averaged_metrics['test_time'],
                metrics=averaged_metrics,
                model=None,
                seed=-1,
                timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))

        return averaged_results
    
    def analyze_stability(self) -> Dict:
        """
        Phân tích stability của các models giữa các seeds
        
        Returns:
            Dict chứa stability analysis
        """
        print(f"\n{'='*100}")
        print(f"STABILITY ANALYSIS")
        print(f"{'='*100}")
        
        model_names = list(self.all_results[self.seeds[0]]['comparator'].results.keys())
        
        analysis = {}
        
        for model_name in model_names:
            accuracies = []
            f1_scores = []
            train_times = []
            test_times = []
            
            for seed, result_dict in self.all_results.items():
                comparator = result_dict['comparator']
                metrics = comparator.results[model_name]
                matched_result = next(result for result in result_dict['results'] if result.model_name == model_name)
                
                accuracies.append(metrics['accuracy'])
                f1_scores.append(metrics['f1_weighted'])
                train_times.append(matched_result.train_time)
                test_times.append(matched_result.test_time)
            
            accuracies = np.array(accuracies)
            f1_scores = np.array(f1_scores)
            train_times = np.array(train_times)
            test_times = np.array(test_times)
            
            analysis[model_name] = {
                'accuracy_mean': np.mean(accuracies),
                'accuracy_std': np.std(accuracies),
                'accuracy_min': np.min(accuracies),
                'accuracy_max': np.max(accuracies),
                'f1_mean': np.mean(f1_scores),
                'f1_std': np.std(f1_scores),
                'f1_min': np.min(f1_scores),
                'f1_max': np.max(f1_scores),
                'train_time_mean': np.mean(train_times),
                'train_time_std': np.std(train_times),
                'test_time_mean': np.mean(test_times),
                'test_time_std': np.std(test_times),
            }
            
            print(f"\n{model_name}:")
            print(f"  Accuracy: {analysis[model_name]['accuracy_mean']:.4f} ± {analysis[model_name]['accuracy_std']:.4f}")
            print(f"           (min: {analysis[model_name]['accuracy_min']:.4f}, max: {analysis[model_name]['accuracy_max']:.4f})")
            print(f"  F1:       {analysis[model_name]['f1_mean']:.4f} ± {analysis[model_name]['f1_std']:.4f}")
            print(f"           (min: {analysis[model_name]['f1_min']:.4f}, max: {analysis[model_name]['f1_max']:.4f})")
            print(f"  Train:    {analysis[model_name]['train_time_mean']:.6f}s ± {analysis[model_name]['train_time_std']:.6f}s")
            print(f"  Test:     {analysis[model_name]['test_time_mean']:.6f}s ± {analysis[model_name]['test_time_std']:.6f}s")
            
            if analysis[model_name]['accuracy_std'] < 0.05:
                print(f"  Stability: Very Stable")
            elif analysis[model_name]['accuracy_std'] < 0.1:
                print(f"  Stability: Somewhat Stable")
            else:
                print(f"  Stability: Unstable")
        
        return analysis
