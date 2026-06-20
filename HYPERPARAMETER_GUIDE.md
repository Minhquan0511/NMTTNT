# 🔧 Hyperparameter Tuning Guide

## KNN

### `k = 5`

- K nhỏ: nhạy hơn nhưng dễ overfitting
- K lớn: ổn định hơn nhưng có thể underfitting
- `k=5` là điểm cân bằng thực dụng cho dataset nhỏ-vừa

### `distance_metric = euclidean`

- Phù hợp với ảnh đã normalize/standardize
- Dễ hiểu, phổ biến, mặc định tốt

## PLA

### `learning_rate = 0.01`

- Đủ nhỏ để ổn định
- Đủ lớn để không quá chậm

### `max_iterations = 1000`

- Cho model đủ thời gian học
- Có thể tăng nếu loss còn giảm ở cuối

### `convergence_threshold = 1e-5`

- Dừng khi cải thiện rất nhỏ
- Giảm thời gian train không cần thiết

## Naive Bayes

### `smoothing = 1e-9`

- Dùng để tránh log(0) error
- `1e-9`: Minimal smoothing, tốt cho large dataset (>1000 samples)
- `1e-6`: Moderate smoothing, tốt cho medium dataset (100-1000 samples)
- `1e-3`: Strong smoothing (Laplace), tốt cho small dataset (<100 samples)

### Thuận lợi:
- Training rất nhanh (O(n) complexity)
- Prediction nhanh
- Hoạt động hợp lý với high-dimensional data

### Nhược điểm:
- Giả định rằng features độc lập (naive assumption)
- Có thể underfitting khi data phức tạp

## Cách tuning

1. Giữ nguyên preprocessing
2. Thay 1 tham số tại một thời điểm
3. So sánh trên validation set
4. Chốt cấu hình tốt nhất
