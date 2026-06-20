"""
Softmax Regression
Implemented from scratch for multi-class classification
"""

import numpy as np
import warnings
warnings.filterwarnings('ignore')


class SoftmaxRegressionClassifier:
    """
    Softmax Regression classifier
    - Linear classifier sử dụng gradient descent
    - Cho multi-class classification
    - Tối ưu cross-entropy loss với softmax
    """
    
    def __init__(self, learning_rate: float = 0.01,
                 max_iterations: int = 1000,
                 convergence_threshold: float = 1e-5,
                 random_seed: int = 42):
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.random_seed = random_seed

        self.weights = None
        self.bias = None
        self.classes = None
        self.n_classes = None
        self.n_features = None
        self.loss_history = None

        np.random.seed(random_seed)

    def _sigmoid(self, z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def _one_hot_encode(self, y: np.ndarray) -> np.ndarray:
        n_samples = len(y)
        one_hot = np.zeros((n_samples, self.n_classes))
        one_hot[np.arange(n_samples), y] = 1
        return one_hot

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes = np.unique(y)
        self.n_classes = len(self.classes)
        self.n_features = X.shape[1]

        y_mapped = np.zeros_like(y)
        for idx, class_label in enumerate(self.classes):
            y_mapped[y == class_label] = idx
        y = y_mapped

        self.weights = np.random.randn(self.n_classes, self.n_features) * 0.01
        self.bias = np.zeros(self.n_classes)
        self.loss_history = []

        print(f"Training Softmax Regression with {len(X)} samples...")

        for iteration in range(self.max_iterations):
            z = np.dot(X, self.weights.T) + self.bias

            if self.n_classes == 2:
                a = self._sigmoid(z)
            else:
                exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
                a = exp_z / np.sum(exp_z, axis=1, keepdims=True)

            y_one_hot = self._one_hot_encode(y)
            loss = -np.mean(np.sum(y_one_hot * np.log(np.clip(a, 1e-15, 1)), axis=1))
            self.loss_history.append(loss)

            dz = a - y_one_hot
            dw = np.dot(dz.T, X) / len(X)
            db = np.mean(dz, axis=0)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if iteration % 100 == 0:
                print(f"   Iteration {iteration}/{self.max_iterations}, Loss: {loss:.6f}")

            if iteration > 0:
                loss_diff = abs(self.loss_history[-2] - self.loss_history[-1])
                if loss_diff < self.convergence_threshold:
                    print(f"Converged at iteration {iteration}")
                    break

        print("Softmax Regression training completed")
        print(f"   Final loss: {self.loss_history[-1]:.6f}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        z = np.dot(X, self.weights.T) + self.bias

        if self.n_classes == 2:
            predictions = (z[:, 0] > 0).astype(int)
        else:
            predictions = np.argmax(z, axis=1)

        return self.classes[predictions]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.dot(X, self.weights.T) + self.bias

        if self.n_classes == 2:
            prob_class_1 = self._sigmoid(z[:, 0])
            proba = np.column_stack([1 - prob_class_1, prob_class_1])
        else:
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            proba = exp_z / np.sum(exp_z, axis=1, keepdims=True)

        return proba

    def get_params(self) -> dict:
        return {
            'learning_rate': self.learning_rate,
            'max_iterations': self.max_iterations,
            'convergence_threshold': self.convergence_threshold
        }

    def set_params(self, **params):
        if 'learning_rate' in params:
            self.learning_rate = params['learning_rate']
        if 'max_iterations' in params:
            self.max_iterations = params['max_iterations']
        if 'convergence_threshold' in params:
            self.convergence_threshold = params['convergence_threshold']
        return self
