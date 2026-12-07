# KẾT QUẢ CHẠY BỔ SUNG HẬU KIỂM: `ST-HYBRID` VỚI `LABEL SMOOTHING ε = 0`

## 1. Định danh Checkpoint & Kiểm chứng bảo toàn bản gốc (Bước 1 & Bước 2)
- **Checkpoint mới (`ST-Hybrid ε = 0`):** `STHybrid/checkpoints/model_optimized_st_hybrid_eps0.keras`
- **Mã băm `SHA256` đầy đủ:** `4f88e4226f8167719c2bcb3037378a373e9bbacc6eea4910779d1bf883e94eb7` (**8 ký tự đầu:** `4f88e422`)
- **Cấu hình huấn luyện:** `TensorFlow 2.18.1 / Keras 3.12.4`, `seed = 42`, `epochs = 18` (hội tụ tốt nhất tại `Epoch 15`, `Val Accuracy = 98.19%`), `batch_size = 64`, `AdamW (wd = 1e-4)`, `CosineDecay (1e-3, alpha = 0.01)`, `Light Skeleton Aug + Mirror 50%`, `label_smoothing = 0.0`.
- **Kiểm chứng không đụng chạm bản gốc:** `ST-Hybrid (ε = 0,05)` giữ nguyên `SHA256: 66fef8ef`; `LandmarkMLP` giữ nguyên `SHA256: bafc4548`; `test.csv` giữ nguyên `SHA256: 78ae423a`.

---

## 2. Bảng đối sánh 3 dòng chuẩn theo yêu cầu Báo cáo (Trên đúng `12.211` mẫu Test Hybrid)

| Mô hình (Mã băm SHA256) | Accuracy (%) [Wilson 95% CI] | Lỗi / 12.211 | Macro F1 (%) | AURC (×10⁻³) ↓ | ECE 15-bin (%) ↓ | Brier ↓ | Cov@0,95 (%) | Webcam 368 (%) | McNemar `p` (vs MLP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LandmarkMLP** (`bafc4548`) | **97.76%** [97.49; 98.01] | 273 | 97.48% | 0.966 | **0.42%** | 0.0330 | 92.70% | 77.72% | *(Chuẩn cơ sở)* |
| **ST-Hybrid gốc, ε = 0,05** (`66fef8ef`) | **97.94%** [97.68; 98.18] | 251 | 97.57% | 0.680 | 3.85% | 0.0326 | 84.23% | 79.08% | `p = 0.1196` |
| **ST-Hybrid mới, ε = 0** (`4f88e422`)* | **97.99%** [97.73; 98.23] | 245 | 97.69% | **0.645** | **0.54%** | **0.0300** | **94.93%** | 79.89% | `p = 0.0538` |

> **Ghi chú minh bạch phương pháp luận (đưa trực tiếp vào báo cáo):** *Cấu hình $\varepsilon = 0$ được lựa chọn để huấn luyện kiểm chứng sau khi quan sát kết quả thí nghiệm cắt bỏ đơn biến (Ablation `E5`) trên tập kiểm thử; do đó đây là **một lượt chạy bổ sung hậu kiểm (post-hoc follow-up run)** nhằm xác nhận cơ chế hiệu chuẩn trên đúng pipeline Keras chính thức, không phải giả thuyết thực nghiệm ấn định trước (pre-registered). Kiểm định chéo `LOSO 5-fold` không chạy lại cho bản $\varepsilon = 0$ do giới hạn thời gian huấn luyện lặp 5 fold; độ trễ CPU (`E7`) giữ nguyên do kiến trúc và `442.397` tham số không thay đổi.*

---

## 3. Chi tiết hai phép kiểm định McNemar 2×2 (Bước 3 — `E1`)

1. **`ST-Hybrid mới (ε = 0, 4f88e422)` so với `LandmarkMLP (bafc4548)` trên `12.211` mẫu:**
   - Bảng chéo 2×2: cả hai cùng đúng `n_11 = 11854`, chỉ `MLP` đúng `n_10 = 84`, chỉ `ST-Hybrid (ε=0)` đúng `n_01 = 112`, cả hai cùng sai `n_00 = 161`.
   - Tổng cặp bất đồng: `196` (chênh lệch ròng `+28` mẫu đúng cho `ST-Hybrid ε=0`).
   - Kiểm định McNemar hiệu chỉnh liên tục: **`χ² = 3.7194`, `p = 0.0538`** (nhị thức chính xác hai phía `p_exact = 0.0535`).

2. **`ST-Hybrid mới (ε = 0, 4f88e422)` so với `ST-Hybrid gốc (ε = 0,05, 66fef8ef)` trên `12.211` mẫu:**
   - Bảng chéo 2×2: cả hai cùng đúng `n_11 = 11906`, chỉ bản `ε=0,05` đúng `n_10 = 54`, chỉ bản `ε=0` đúng `n_01 = 60`, cả hai cùng sai `n_00 = 191`.
   - Tổng cặp bất đồng: `114` (chênh lệch ròng `+6` mẫu đúng cho `ST-Hybrid ε=0`).
   - Kiểm định McNemar hiệu chỉnh liên tục: **`χ² = 0.2193`, `p = 0.6396`** (nhị thức chính xác hai phía `p_exact = 0.6398`).

3. **Đối xứng hai tay (`24.422` mẫu = `12.211` tay gốc + `12.211` lật gương):**
   - Tay gốc: `97.99%` (245 lỗi) | Lật gương: `98.05%` (238 lỗi) | Tổng hợp 2 tay: **`98.02%`** (Macro F1 = `97.73%`).

---

## 4. Bảng chọn lọc tại cùng mức Độ phủ `80%–100%` (Bước 4 — `E6`)

| Độ phủ mục tiêu | Số mẫu nhận | MLP Lỗi (Acc %, τ_eff) | ST-Hybrid ε=0,05 Lỗi (Acc %, τ_eff) | ST-Hybrid ε=0 Lỗi (Acc %, τ_eff) |
| :---: | :---: | :---: | :---: | :---: |
| **100%** | 12,211 | 273 (97.76%, τ=0.067) | 251 (97.94%, τ=0.146) | **245 (97.99%, τ=0.202)** |
| **98%** | 11,967 | 130 (98.91%, τ=0.599) | 122 (98.98%, τ=0.621) | **115 (99.04%, τ=0.740)** |
| **96%** | 11,723 | 71 (99.39%, τ=0.834) | 60 (99.49%, τ=0.809) | **49 (99.58%, τ=0.920)** |
| **95%** | 11,600 | 57 (99.51%, τ=0.894) | 47 (99.59%, τ=0.855) | **31 (99.73%, τ=0.949)** |
| **90%** | 10,990 | 19 (99.83%, τ=0.984) | 13 (99.88%, τ=0.933) | **11 (99.90%, τ=0.989)** |
| **85%** | 10,379 | 12 (99.88%, τ=0.993) | 4 (99.96%, τ=0.949) | **6 (99.94%, τ=0.996)** |
| **80%** | 9,769 | 8 (99.92%, τ=0.996) | 3 (99.97%, τ=0.954) | **4 (99.96%, τ=0.998)** |

---

## 5. Phân rã nguồn `ASL_Raw` & `Webcam 368 mẫu` theo 5 thành viên (Bước 5a — `E4`)

| Nguồn / Thành viên | Số mẫu | LandmarkMLP (%) | ST-Hybrid ε=0,05 (%) | ST-Hybrid ε=0 (%) [Wilson 95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| **ASL_Raw (Kaggle)** | 11,843 | 98.39% | 98.53% | **98.56%** [98.3; 98.8] |
| **Tổng Webcam (5 thành viên)** | 368 | 77.72% | 79.08% | **79.89%** [75.5; 83.7] |
| **Ngô Gia Bảo** | 106 | 78.30% | 81.13% | **81.13%** [72.7; 87.4] |
| **Nguyễn Minh Đạt** | 99 | 78.79% | 89.90% | **88.89%** [81.2; 93.7] |
| **Phạm Quang Khải** | 63 | 69.84% | 71.43% | **73.02%** [61.0; 82.4] |
| **Võ Duy Tiến** | 56 | 89.29% | 76.79% | **80.36%** [68.2; 88.7] |
| **Trịnh Nguyễn Hoàng Việt** | 44 | 70.45% | 63.64% | **65.91%** [51.1; 78.1] |
