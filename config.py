"""
Configuration file for AI Classification Project
"""

RANDOM_SEED = 42

DATASET_CONFIG = {
    'train_test_split': 0.8,
    'validation_split': 0.2,
    'image_size': (32, 32),
    'normalize': True,
}

ALGORITHM_PARAMS = {
    'KNN': {
        'k': 5,
        'distance_metric': 'euclidean'
    },
    'Softmax Regression': {
        'learning_rate': 0.02,
        'max_iterations': 300,
        'convergence_threshold': 1e-4
    },
    'Naive Bayes': {
        'smoothing': 1e-9,
    }
}

EVALUATION_CONFIG = {
    'cross_validation_folds': 5,
    'random_state': RANDOM_SEED,
    'default_seeds': [42, 7, 123, 2024, 999],
    'metrics': ['accuracy', 'precision', 'recall', 'f1', 'confusion_matrix', 'roc_auc'],
    'compute_time': True
}

PREPROCESSING_CONFIG = {
    'flatten_images': True,
    'standardize': True,
    'pca_components': 128,
}

VISUALIZATION_CONFIG = {
    'figsize': (15, 15),
    'dpi': 100,
    'style': 'seaborn-v0_8-darkgrid'
}
