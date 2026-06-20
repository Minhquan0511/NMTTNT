"""
K-Nearest Neighbors Classifier
Implemented from scratch without using scikit-learn classifier
"""

import numpy as np
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class KNNClassifier:
    """
    K-Nearest Neighbors Classifier
    """
    
    def __init__(self, k: int = 5, metric: str = 'euclidean'):
        """
        Args:
            k: Số hàng xóm gần nhất
            metric: 'euclidean', 'manhattan', hoặc 'cosine'
        """
        self.k = k
        self.metric = metric
        self.X_train = None
        self.y_train = None
        self.n_classes = None
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Lưu training data (KNN là lazy learning)
        
        Args:
            X: Training features shape (n_samples, n_features)
            y: Training labels shape (n_samples,)
        """
        self.X_train = X.copy()
        self.y_train = y.copy()
        self.n_classes = len(np.unique(y))
        print(f"KNN fitted with {len(X)} samples, k={self.k}, metric={self.metric}")
        
    def _compute_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        """
        Tính khoảng cách giữa 2 điểm
        
        Args:
            x1: Vector 1
            x2: Vector 2
            
        Returns:
            Khoảng cách
        """
        if self.metric == 'euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        elif self.metric == 'manhattan':
            return np.sum(np.abs(x1 - x2))
        elif self.metric == 'cosine':
            dot_product = np.dot(x1, x2)
            norm_x1 = np.linalg.norm(x1)
            norm_x2 = np.linalg.norm(x2)
            if norm_x1 == 0 or norm_x2 == 0:
                return 1.0
            similarity = dot_product / (norm_x1 * norm_x2)
            return 1 - similarity
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def _compute_batch_distances(self, X_batch: np.ndarray) -> np.ndarray:
        if self.metric == 'euclidean':
            batch_norm = np.sum(X_batch ** 2, axis=1, keepdims=True)
            train_norm = np.sum(self.X_train ** 2, axis=1)
            distances_sq = np.maximum(batch_norm + train_norm - 2 * (X_batch @ self.X_train.T), 0.0)
            return np.sqrt(distances_sq)

        if self.metric == 'manhattan':
            return np.sum(np.abs(X_batch[:, None, :] - self.X_train[None, :, :]), axis=2)

        if self.metric == 'cosine':
            batch_norms = np.linalg.norm(X_batch, axis=1, keepdims=True)
            train_norms = np.linalg.norm(self.X_train, axis=1, keepdims=True).T
            denominator = np.maximum(batch_norms * train_norms, 1e-12)
            similarity = (X_batch @ self.X_train.T) / denominator
            return 1 - similarity

        raise ValueError(f"Unknown metric: {self.metric}")

    def _get_neighbors(self, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
        neighbor_indices = []

        for start_idx in range(0, len(X), batch_size):
            X_batch = X[start_idx:start_idx + batch_size]
            distances = self._compute_batch_distances(X_batch)
            k_indices = np.argpartition(distances, kth=min(self.k, len(self.X_train)) - 1, axis=1)[:, :self.k]
            neighbor_indices.append(k_indices)

        return np.vstack(neighbor_indices)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        neighbor_indices = self._get_neighbors(X)
        predictions = np.empty(len(X), dtype=self.y_train.dtype)

        for idx, k_indices in enumerate(neighbor_indices):
            k_nearest_labels = self.y_train[k_indices]
            unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
            predictions[idx] = unique_labels[np.argmax(counts)]

        return predictions
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        proba = np.zeros((len(X), self.n_classes))
        neighbor_indices = self._get_neighbors(X)

        for idx, k_indices in enumerate(neighbor_indices):
            k_nearest_labels = self.y_train[k_indices]
            unique_labels, counts = np.unique(k_nearest_labels, return_counts=True)
            for label, count in zip(unique_labels, counts):
                proba[idx, label] = count / len(k_indices)

        return proba
    
    def get_params(self) -> dict:
        return {'k': self.k, 'metric': self.metric}
    
    def set_params(self, **params):
        if 'k' in params:
            self.k = params['k']
        if 'metric' in params:
            self.metric = params['metric']
        return self
