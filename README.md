# StaticSL — Hệ Thống Nhận Diện Ngôn Ngữ Ký Hiệu Tĩnh ASL (Đối Sánh 3 Kiến Trúc: MLP, ST-Hybrid & YOLOv11n)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Khai810/staticsl/blob/main/StaticSL_All_Models_Comparison.ipynb)

Kho mã nguồn hợp nhất toàn bộ **3 nhánh mô hình của Nhóm 10**, dùng chung kho dữ liệu chuẩn hóa tỷ lệ **5/3/2** và tích hợp sẵn **1 Notebook tổng hợp duy nhất** để xem trực quan, huấn luyện lại trên Google Colab và đối sánh toàn diện cả 3 kiến trúc.

---

## 1. Cấu Trúc Thư Mục Tổ Chức Chuẩn Hóa

```text
staticsl/
├── StaticSL_All_Models_Comparison.ipynb  # 🌟 NOTEBOOK TỔNG HỢP DUY NHẤT: XEM, HUẤN LUYỆN & SO SÁNH 3 MODEL
│
├── MLP/                                  # [Model 1] LandmarkMLP (PyTorch) & Ứng dụng Camera/GUI
│   ├── app_camera.py                     # Camera thời gian thực (HUD + khung xương bàn tay 5 màu)
│   ├── app_gui.py                        # Giao diện ghép từ & phát âm câu
│   ├── checkpoints/                      # model1_mlp_best.pth (SHA256: bafc4548...)
│   ├── configs/config.yaml               # Cấu hình huấn luyện MLP (tự động đọc ../data/hybrid_manifest)
│   └── src/models/model1_mlp/            # Kiến trúc mạng, train.py & evaluate.py
│
├── STHybrid/                             # [Model 2] Optimized ST-Hybrid (Conv1D + Spatial Transformer + Gated Fusion)
│   ├── checkpoints/                      # model_optimized_st_hybrid.{keras,tflite,jit.pt} (SHA256: 66fef8ef...)
│   ├── configs/config.py                 # Cấu hình siêu tham số & đường dẫn dùng chung ../data
│   ├── notebooks/                        # End_to_End_Sign_Language_Optimization.ipynb
│   ├── plots/ & reports/                 # Biểu đồ phân tích chuyên sâu của nhánh ST-Hybrid
│   └── src/                              # st_hybrid.py, datasets, preprocessing, training/train_optimized.py
│
├── YOLO/                                 # [Model 3] YOLOv11n Auto V2 (Phát hiện & Phân loại trực tiếp ảnh RGB)
│   ├── checkpoints/                      # model_yolo11n_best.pt + ARTIFACTS.json (liên kết Auto V2 best_macro_f1.pt)
│   ├── configs/                          # Cấu hình huấn luyện Auto V2 đã khóa
│   ├── reports/baseline_20261114/        # Kết quả 50 epoch trên Tesla T4 & bộ biểu đồ chuẩn 300 DPI
│   ├── scripts/train_release.py          # CLI huấn luyện, kiểm định & phân tích YOLOv11n
│   └── src/asl_yolo/                     # Pipeline huấn luyện & validator của nhánh YOLO
│
├── data/                                 # Kho dữ liệu dùng chung 100% cho cả 3 mô hình
│   ├── hybrid_manifest/                  # train.csv (30.538), val.csv (18.323), test.csv (12.217)
│   ├── landmarks/                        # landmarks_raw.csv & landmarks_captured.csv
│   └── raw/                              # Ảnh gốc asl-alphabet & custom_captured (5 thành viên)
│
└── comparison_results/                   # Toàn bộ kết quả & biểu đồ đối sánh chéo 3 mô hình (300 DPI)
    ├── plots/                            # 14 biểu đồ 300 DPI (Risk–Coverage, ECE, CM 12.211, Ablation, App HUD...)
    ├── reports/                          # Các tệp JSON/CSV thống kê, McNemar, LOSO, Latency & verification_report.json
    └── scripts/                          # Bộ script tái lập thực nghiệm & verify_phase2_deliverables.py
```

---

## 2. Xem & So Sánh Toàn Bộ 3 Mô Hình Trong 1 File Duy Nhất

Mở tệp **[`StaticSL_All_Models_Comparison.ipynb`](StaticSL_All_Models_Comparison.ipynb)** ngay trên GitHub, VS Code hoặc bấm nút **Open in Colab** ở đầu trang:
- **Xem ngay không cần chờ chạy:** Toàn bộ bảng số liệu đối sánh, kiểm định thống kê McNemar 2×2, phân tích theo 5 thành viên, F1 28 lớp, Risk–Coverage cùng độ phủ, ECE, Controlled Ablation 5 cấu hình, 5-Fold LOSO, độ trễ End-to-End CPU (`N = 500` khung hình) và toàn bộ biểu đồ 300 DPI đã được **render sẵn bên trong Notebook**.
- **Huấn luyện lại từ đầu trên Google Colab GPU:** Trong Cell cấu hình của Notebook, bật `RUN_TRAIN_MLP = True`, `RUN_TRAIN_STHYBRID = True` (hoặc `RUN_TRAIN_YOLO = True` kèm Google Drive bundle) để huấn luyện trực tiếp trên GPU T4.

---

## 3. Lệnh Chạy Nhanh Từng Mô Hình Qua Terminal

```bash
# 1. Huấn luyện từ đầu Model 1 (LandmarkMLP)
cd MLP && python -m src.models.model1_mlp.train

# 2. Huấn luyện từ đầu Model 2 (Optimized ST-Hybrid)
cd STHybrid && python -m src.training.train_optimized

# 3. Chạy ứng dụng Camera thời gian thực (khung xương bàn tay 5 màu)
cd MLP && python app_camera.py

# 4. Kiểm tra tự động toàn bộ kết quả & cấu trúc kho lưu trữ
python comparison_results/scripts/verify_phase2_deliverables.py
```
