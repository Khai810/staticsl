# Ghi chú nhánh `st-hybrid-eps0-followup` — Thử nghiệm hậu kiểm `ST-Hybrid` với `Label Smoothing ε = 0`

## 1. Mục đích
Nhánh này lưu trữ kết quả của lượt chạy kiểm chứng bổ sung hậu kiểm (*post-hoc follow-up run*) cho mô hình **Nhánh 2 (`ST-Hybrid`)** khi tắt `Label Smoothing` (`ε = 0.0` thay cho `0.05` ở bản gốc `66fef8ef`), thực hiện theo đúng quy trình trong tài liệu *Hướng dẫn chạy lại ST-Hybrid với ε = 0*.

- **Bảo toàn bản gốc:** Toàn bộ checkpoint khóa chính trên nhánh `main` (`LandmarkMLP` `bafc4548`, `ST-Hybrid ε = 0.05` `66fef8ef`, `test.csv` `78ae423a`) được giữ nguyên hoàn toàn, không sửa đổi hay ghi đè.
- **Minh bạch phương pháp luận:** Cấu hình `ε = 0.0` được chọn *sau khi* quan sát kết quả thí nghiệm cắt bỏ đơn biến `E5` trên tập test, nên đây là lượt chạy bổ sung hậu kiểm trên đúng pipeline TensorFlow/Keras 3 chính thức (`epochs = 18`, `batch_size = 64`, `seed = 42`).

---

## 2. Những gì đã thực hiện
1. **Bước 1 — Huấn luyện bản mới (`ε = 0.0`):**
   - Chạy cùng pipeline Keras 3 (`AdamW`, `CosineDecay 1e-3 → alpha=0.01`, `Light Skeleton Aug + Mirror 50%`, `seed = 42`, `18 epoch`, `batch_size = 64`) trên đúng tập chia `Hybrid 5/3/2` (`30.538 / 18.323 / 12.217`).
   - Hội tụ tốt nhất tại **Epoch 15/18** (`Val Accuracy = 98,19%`).
   - Lưu tại: `STHybrid/checkpoints/model_optimized_st_hybrid_eps0.keras`.
2. **Bước 2 — Khóa mã băm `SHA256`:**
   - `4f88e4226f8167719c2bcb3037378a373e9bbacc6eea4910779d1bf883e94eb7` (**8 ký tự đầu:** `4f88e422`).
3. **Bước 3 — Chạy lại `E1` (`12.211` mẫu Test Hybrid) & `McNemar 2×2`:**
   - `ST-Hybrid (ε = 0, 4f88e422)`: **`97,99%`** (`245` lỗi), `Macro F1 = 97,69%`, tổng hợp 2 tay (`24.422` mẫu) đạt **`98,02%`**.
   - McNemar vs `LandmarkMLP (bafc4548)`: `n_10 = 84`, `n_01 = 112` (`+28` mẫu), `χ² = 3,7194`, **`p = 0,0538`**.
   - McNemar vs `ST-Hybrid gốc (66fef8ef)`: `n_10 = 54`, `n_01 = 60` (`+6` mẫu), `χ² = 0,2193`, **`p = 0,6396`**.
4. **Bước 4 — Chạy lại `E6` (`AURC`, `ECE 15-bin`, `Brier`, `Cov@0,95`):**
   - `AURC = 0,645 × 10⁻³` (giảm `33,2%` so với `MLP 0,966 × 10⁻³`; ở độ phủ `95%` chỉ còn `31` lỗi).
   - `ECE 15-bin` giảm **7,1 lần** từ `3,85%` xuống **`0,54%`**; `Brier = 0,0300`; `Cov@0,95` tăng từ `84,23%` lên **`94,93%`**.
5. **Bước 5a — Chạy lại `E4` (`Webcam 368`):**
   - Đạt **`79,89%`** trên `368` mẫu webcam (`Bảo: 81,13%`, `Đạt: 88,89%`, `Khải: 73,02%`, `Tiến: 80,36%`, `Việt: 65,91%`).
   - *Không chạy lại `LOSO 5-fold` (do chi phí huấn luyện 5 fold) và `E7` (độ trễ CPU không đổi vì kiến trúc `438.941` / `442.397` tham số giữ nguyên).*

---

## 3. Tệp mới thêm trên nhánh này
- `NOTES_ST_HYBRID_EPS0.md` — Tài liệu ghi chú này.
- `STHybrid/checkpoints/model_optimized_st_hybrid_eps0.keras` — Checkpoint mới (`SHA256: 4f88e422`).
- `comparison_results/scripts/run_st_hybrid_eps0_followup.py` — Script tự động chạy Bước 1 → Bước 4 + `Webcam 368` (hỗ trợ `--skip-train` để tái chạy phần đánh giá).
- `comparison_results/reports/st_hybrid_eps0_followup_summary.md` — Bảng đối sánh 3 dòng chuẩn & chi tiết kết quả.
- `comparison_results/reports/st_hybrid_eps0_followup_report.json` & `st_hybrid_eps0_training_history.json` — Số liệu JSON đầy đủ.
- `comparison_results/reports/st_hybrid_eps0_predictions_12211.csv` — Dự đoán từng mẫu trên `12.211` mẫu.
- `comparison_results/plots/fig_risk_coverage_3way_eps0.png` & `fig_reliability_diagram_3way_eps0.png` — Biểu đồ 300 DPI đối sánh 3 mô hình.

---

## 4. Lệnh tái lập nhanh (chỉ đánh giá lại từ checkpoint đã lưu)
```bash
python comparison_results/scripts/run_st_hybrid_eps0_followup.py --skip-train
```
