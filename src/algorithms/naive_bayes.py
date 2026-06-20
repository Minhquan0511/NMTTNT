"""
Naive Bayes Classifier
Implemented from scratch using Gaussian Naive Bayes
"""

import numpy as np
from typing import Tuple
import warnings
warnings.filterwarnings('ignore')


class GaussianNaiveBayesClassifier:
    """
    Gaussian Naive Bayes Classifier
    - Giả định: các features theo distribution Gaussian
    - Giả định: các features độc lập với nhau (naive assumption)
    - P(y|X) = P(X|y) * P(y) / P(X)
    """
    
    def __init__(self, smoothing: float = 1e-9):
        """
        Args:
            smoothing: Giá trị smooth nhỏ để tránh log(0)
        """
        self.smoothing = smoothing
        self.class_priors = None
        self.class_means = None
        self.class_stds = None
        self.classes = None
        self.n_classes = None
        self.n_features = None
        
    def fit(self, X: np.ndarray, y: np.ndarray):
        """
        Training Naive Bayes model
        Tính toán mean, std, và prior probability cho mỗi class
        
        Args:
            X: Training features shape (n_samples, n_features)
            y: Training labels shape (n_samples,)
        """
        self.classes = np.unique(y)
        self.n_classes = len(self.classes)
        self.n_features = X.shape[1]
        
        self.class_priors = np.zeros(self.n_classes)
        self.class_means = np.zeros((self.n_classes, self.n_features))
        self.class_stds = np.zeros((self.n_classes, self.n_features))
        
        for idx, class_label in enumerate(self.classes):
            X_c = X[y == class_label]
            
            self.class_priors[idx] = len(X_c) / len(X)
            
            self.class_means[idx, :] = X_c.mean(axis=0)
            self.class_stds[idx, :] = X_c.std(axis=0) + self.smoothing
        
        print(f"Gaussian Naive Bayes fitted with {len(X)} samples")
        print(f"Classes: {self.classes}")
        print(f"Priors: {dict(zip(self.classes, self.class_priors))}")
        
    def _calculate_likelihood(self, x: np.ndarray, class_idx: int) -> float:
        """
        Tính P(X|y) = Product of P(xi|y) cho tất cả features
        
        Giả định Gaussian distribution:
        P(xi|y) = (1 / sqrt(2*pi*sigma^2)) * exp(-(xi - mean)^2 / (2*sigma^2))
        
        Args:
            x: Feature vector
            class_idx: Index của class
            
        Returns:
            Log-likelihood để tránh numerical underflow
        """
        mean = self.class_means[class_idx]
        std = self.class_stds[class_idx]
        
        log_prob = -0.5 * np.sum(np.log(2 * np.pi * std ** 2))
        log_prob += -0.5 * np.sum(((x - mean) ** 2) / (std ** 2))
        
        return log_prob
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán label: argmax P(y|X)
        P(y|X) ∝ P(X|y) * P(y)
        
        Args:
            X: Features shape (n_samples, n_features)
            
        Returns:
            Predicted labels shape (n_samples,)
        """
        predictions = []
        
        for x in X:
            posteriors = []
            
            for idx in range(self.n_classes):
                log_prior = np.log(self.class_priors[idx])
                
                log_likelihood = self._calculate_likelihood(x, idx)
                
                log_posterior = log_prior + log_likelihood
                posteriors.append(log_posterior)
            
            class_idx = np.argmax(posteriors)
            predictions.append(self.classes[class_idx])
        
        return np.array(predictions)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Tính xác suất cho từng class: exp(log_posterior) / sum(exp(log_posteriors))
        
        Args:
            X: Features shape (n_samples, n_features)
            
        Returns:
            Probabilities shape (n_samples, n_classes)
        """
        proba = np.zeros((len(X), self.n_classes))
        
        for i, x in enumerate(X):
            posteriors = []
            
            for idx in range(self.n_classes):
                log_prior = np.log(self.class_priors[idx])
                log_likelihood = self._calculate_likelihood(x, idx)
                log_posterior = log_prior + log_likelihood
                posteriors.append(log_posterior)
            
            posteriors = np.array(posteriors)
            posteriors = posteriors - np.max(posteriors)
            proba[i] = np.exp(posteriors) / np.sum(np.exp(posteriors))
        
        return proba
    
    def get_params(self) -> dict:
        """Trả về parameters của model"""
        return {'smoothing': self.smoothing}
    
    def set_params(self, **params):
        """Set parameters của model"""
        if 'smoothing' in params:
            self.smoothing = params['smoothing']
        return self
