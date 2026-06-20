# ⚡ Quick Reference - Hyperparameter Selection

## KNN

- `k = 5`: cân bằng bias/variance cho dataset nhỏ-vừa
- `distance_metric = 'euclidean'`: phù hợp cho ảnh sau normalize/standardize

## PLA

- `learning_rate = 0.01`: an toàn, ổn định
- `max_iterations = 1000`: đủ lớn để hội tụ trong đa số trường hợp
- `convergence_threshold = 1e-5`: dừng sớm khi cải thiện rất nhỏ

## Naive Bayes

- `smoothing = 1e-9`: tránh log(0) error khi tính likelihood
  - Dùng 1e-9 khi dataset lớn
  - Dùng 1e-3 (Laplace smoothing) khi dataset nhỏ

## Khi nào thay đổi

- Accuracy thấp: thử k khác (KNN), tăng learning rate (PLA), hoặc tăng smoothing (Naive Bayes)
- Training chậm: tăng learning rate hoặc giảm iterations
- Loss dao động: giảm learning rate (PLA)
- NaN/Inf trong probabilities: tăng smoothing (Naive Bayes)
