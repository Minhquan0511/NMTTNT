"""
Image Processing Module
Xử lý ảnh động vật: resize, normalize, flatten, standardize
"""

import numpy as np
from pathlib import Path
from PIL import Image
from typing import Tuple, Dict
import warnings
warnings.filterwarnings('ignore')


SUPPORTED_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}


class SimpleStandardScaler:
    """Lightweight StandardScaler implementation using NumPy only."""

    def __init__(self):
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class SimplePCA:
    """Lightweight PCA implementation using NumPy SVD."""

    def __init__(self, n_components: int):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray):
        self.mean_ = X.mean(axis=0)
        X_centered = X - self.mean_

        _, singular_values, vt = np.linalg.svd(X_centered, full_matrices=False)
        n_components = min(self.n_components, vt.shape[0])
        self.components_ = vt[:n_components]

        explained_variance = (singular_values ** 2) / max(len(X) - 1, 1)
        total_variance = explained_variance.sum()
        if total_variance > 0:
            self.explained_variance_ratio_ = explained_variance[:n_components] / total_variance
        else:
            self.explained_variance_ratio_ = np.zeros(n_components)

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class ImageProcessor:
    """
    Xử lý ảnh - load, preprocess, split dataset
    """
    
    def __init__(self, image_size: Tuple[int, int] = (64, 64), 
                 random_seed: int = 42):
        """
        Args:
            image_size: Kích thước resize ảnh (height, width)
            random_seed: Seed cho reproducibility
        """
        self.image_size = image_size
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
    def load_images_from_directory(self, directory: str, 
                                  label_mapping: Dict[str, int] = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Load ảnh từ thư mục. Cấu trúc thư mục:
        directory/
            class1/
                image1.jpg
                image2.jpg
            class2/
                image1.jpg
                
        Args:
            directory: Đường dẫn thư mục chứa dữ liệu
            label_mapping: Mapping từ tên folder sang label số
            
        Returns:
            images: np.ndarray shape (n_samples, height, width, 3)
            labels: np.ndarray shape (n_samples,)
            label_mapping: Dict mapping class name -> label
        """
        directory = Path(directory)
        images = []
        labels = []

        def has_supported_images(class_dir: Path) -> bool:
            return any(
                file_path.is_file() and file_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                for file_path in class_dir.iterdir()
            )
        
        if label_mapping is None:
            label_mapping = {}
            class_dirs = sorted([
                d for d in directory.iterdir()
                if d.is_dir() and has_supported_images(d)
            ])
            for idx, class_dir in enumerate(class_dirs):
                label_mapping[class_dir.name] = idx
        
        print(f"Loading images from {directory}")
        print(f"Classes: {label_mapping}")
        
        for class_name, class_idx in label_mapping.items():
            class_dir = directory / class_name
            if not class_dir.exists():
                print(f"Thư mục {class_dir} không tồn tại, bỏ qua")
                continue
                
            image_files = [f for f in class_dir.iterdir() 
                          if f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS]
            
            print(f"Loading {len(image_files)} images từ class '{class_name}'...")
            
            for img_file in image_files:
                try:
                    img = Image.open(img_file).convert('RGB')
                    img = img.resize(self.image_size, Image.Resampling.LANCZOS)
                    images.append(np.array(img))
                    labels.append(class_idx)
                except Exception as e:
                    print(f"Error loading {img_file}: {e}")
                    continue
        
        if len(images) == 0:
            raise ValueError(f"Không tìm thấy ảnh nào trong {directory}")
        
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"Loaded {len(images)} images")
        print(f"Shape: {images.shape}")
        
        return images, labels, label_mapping
    
    def normalize_images(self, images: np.ndarray) -> np.ndarray:
        """
        Normalize pixel values từ [0, 255] -> [0, 1]
        """
        return images.astype(np.float32) / 255.0
    
    def flatten_images(self, images: np.ndarray) -> np.ndarray:
        """
        Flatten ảnh từ (n, h, w, 3) -> (n, h*w*3)
        """
        n_samples = images.shape[0]
        return images.reshape(n_samples, -1)
    
    def standardize_features(self, X_train: np.ndarray, 
                            X_test: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, SimpleStandardScaler]:
        """
        Standardize features: (X - mean) / std
        FIT trên training set, TRANSFORM cả train và test
        
        Args:
            X_train: Training features
            X_test: Test features (optional)
            
        Returns:
            X_train_scaled, X_test_scaled (hoặc None), scaler
        """
        scaler = SimpleStandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        
        X_test_scaled = None
        if X_test is not None:
            X_test_scaled = scaler.transform(X_test)
        
        print(f"Features standardized")
        print(f"Mean: {X_train_scaled.mean():.4f}, Std: {X_train_scaled.std():.4f}")
        
        return X_train_scaled, X_test_scaled, scaler

    def reduce_dimensionality(self, X_train: np.ndarray,
                              X_test: np.ndarray = None,
                              n_components: int = 128) -> Tuple[np.ndarray, np.ndarray, SimplePCA]:
        """
        Giảm chiều dữ liệu bằng PCA, fit trên train set.

        Args:
            X_train: Training features
            X_test: Test/validation features (optional)
            n_components: Số chiều cần giữ lại

        Returns:
            X_train_reduced, X_test_reduced (hoặc None), reducer
        """
        reducer = SimplePCA(n_components=n_components)
        X_train_reduced = reducer.fit_transform(X_train)

        X_test_reduced = None
        if X_test is not None:
            X_test_reduced = reducer.transform(X_test)

        explained = 0.0
        if reducer.explained_variance_ratio_ is not None:
            explained = float(np.sum(reducer.explained_variance_ratio_))

        print(f"PCA reduced features: {X_train.shape[1]} -> {X_train_reduced.shape[1]}")
        print(f"Explained variance retained: {explained:.4f}")

        return X_train_reduced, X_test_reduced, reducer
    
    def preprocess_pipeline(self, images: np.ndarray, 
                           normalize: bool = True,
                           flatten: bool = True) -> np.ndarray:
        """
        Pipeline xử lý ảnh hoàn chỉnh:
        1. Normalize
        2. Flatten
        
        Args:
            images: np.ndarray shape (n, h, w, 3)
            normalize: Có normalize pixel values
            flatten: Có flatten ảnh
            
        Returns:
            Processed images
        """
        print(f"\nPreprocessing {len(images)} images...")
        
        if normalize:
            images = self.normalize_images(images)
            print(f"Normalized images")
        
        if flatten:
            images = self.flatten_images(images)
            print(f"Flattened images to shape {images.shape}")
        
        return images
    
    def split_dataset(self, X: np.ndarray, y: np.ndarray,
                     train_size: float = 0.8,
                     validation_split: float = 0.2) -> Dict:
        """
        Split dataset thành train/validation/test
        
        Args:
            X: Features
            y: Labels
            train_size: Proportion cho training set
            validation_split: Proportion của train set dùng làm validation
            
        Returns:
            Dict với keys: X_train, X_val, X_test, y_train, y_val, y_test
        """
        print(f"\nSplitting dataset...")
        
        def stratified_split(X_data, y_data, test_fraction):
            rng = np.random.default_rng(self.random_seed)
            train_idx, test_idx = [], []
            for cls in np.unique(y_data):
                cls_idx = np.where(y_data == cls)[0]
                rng.shuffle(cls_idx)
                n_test = max(1, int(len(cls_idx) * test_fraction))
                test_idx.extend(cls_idx[:n_test])
                train_idx.extend(cls_idx[n_test:])
            train_idx = np.array(train_idx)
            test_idx = np.array(test_idx)
            rng.shuffle(train_idx)
            rng.shuffle(test_idx)
            return X_data[train_idx], X_data[test_idx], y_data[train_idx], y_data[test_idx]

        X_train, X_test, y_train, y_test = stratified_split(X, y, 1 - train_size)

        X_train, X_val, y_train, y_val = stratified_split(X_train, y_train, validation_split)
        
        print(f"   Train set: {X_train.shape[0]} samples")
        print(f"   Validation set: {X_val.shape[0]} samples")
        print(f"   Test set: {X_test.shape[0]} samples")
        
        unique_train, counts_train = np.unique(y_train, return_counts=True)
        print(f"Class distribution (train): {dict(zip(unique_train, counts_train))}")
        
        return {
            'X_train': X_train,
            'X_val': X_val,
            'X_test': X_test,
            'y_train': y_train,
            'y_val': y_val,
            'y_test': y_test
        }


def create_sample_dataset(output_dir: str = "/tmp/animal_dataset",
                         n_classes: int = 3,
                         samples_per_class: int = 30):
    """
    Tạo sample dataset ảnh ngẫu nhiên để test
    
    Args:
        output_dir: Thư mục chứa dataset
        n_classes: Số lớp
        samples_per_class: Số ảnh per class
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    class_names = [f"animal_class_{i}" for i in range(n_classes)]
    
    print(f"Creating sample dataset with {n_classes} classes...")
    
    for class_name in class_names:
        class_dir = output_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        for i in range(samples_per_class):
            img_array = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
            img = Image.fromarray(img_array)
            img.save(class_dir / f"image_{i}.jpg")
    
            print(f"Sample dataset created at {output_dir}")
    return str(output_dir)
