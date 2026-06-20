#!/usr/bin/env python3
"""
🎬 TLDR - CHẠY DEMO NGAY BÂY GIỜ

Không cần đọc gì cả, cứ chạy 2 lệnh này:

    cd "/Users/nguyenquangminh/Downloads/Project AI"
    python run_demo.py

✨ Kết thúc! 

Outputs sẽ lưu trong: results/plots/
"""

# Hoặc chạy script này để nhận hướng dẫn
if __name__ == "__main__":
    print("""
╔════════════════════════════════════════════════════════════════════════════════╗
║                                                                                ║
║                   🚀 DEMO PROJECT - QUICK START 🚀                            ║
║                                                                                ║
╚════════════════════════════════════════════════════════════════════════════════╝

3️⃣ CÁCH CHẠY:

  CÁCH 1: Terminal (RECOMMENDED)
  ─────────────────────────────
  $ cd "/Users/nguyenquangminh/Downloads/Project AI"
  $ python run_demo.py

  → Full pipeline chạy tự động, mất ~2-3 phút

  CÁCH 2: Terminal (Quick)  
  ─────────────────────────
  $ python run_demo.py --quick

  → Nhanh hơn, mất ~30 giây

  CÁCH 3: Jupyter Notebook
  ──────────────────────
  $ jupyter notebook main_analysis.ipynb
  
  → Chạy cell by cell, dễ debug


📊 KẾT QUẢ OUTPUT:

  results/plots/
  ├── 01_accuracy_comparison.png      ← Compare models
  ├── 02_metrics_heatmap.png          ← All metrics
  ├── 03_confusion_matrices.png       ← Misclassifications  
  ├── 04_training_time.png            ← Speed
  ├── 05_f1_score.png                 ← F1 scores
  └── 06_summary_dashboard.png        ← MAIN SUMMARY ⭐

  Plus: Console output với detailed metrics


💡 KHI NÀO DÙNG CÁI NÀO:

  - Quick test?           → python run_demo.py --quick
  - Demo/presentation?    → python run_demo.py (full)
  - Learning code?        → jupyter notebook main_analysis.ipynb
  - Tuning parameters?    → Edit config.py + python run_demo.py


📚 CẦN HIỂU GÌ HƠN:

  README.md              ← Giải thích project
  RUNME.md               ← Cách chạy chi tiết
  README_PARAMS.md       ← Quick ref hyperparameters
  HYPERPARAMETER_GUIDE.md ← Deep dive tuning
  config.py              ← Tham số thực tế trong code


🎯 RECOMMENDED FLOW:

  1. Chạy: python run_demo.py --quick
  2. Xem: open results/plots/06_summary_dashboard.png
  3. Đọc: RUNME.md (nếu có lỗi)
  4. Hiểu: README_PARAMS.md (optional)
  5. Thử: Sửa config.py + chạy lại


⚡ FASTEST WAY TO DEMO:

  # Copy-paste 3 dòng này:
  
  cd "/Users/nguyenquangminh/Downloads/Project AI"
  python run_demo.py
  open results/plots/06_summary_dashboard.png


🎉 You're good to go!

""")
