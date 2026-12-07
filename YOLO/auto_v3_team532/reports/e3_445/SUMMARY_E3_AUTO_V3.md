# E3: chạy lại với YOLOv11n Auto V3 (2026-12-07, bản sửa đệm ảnh)

**Tập ảnh:** 445 ảnh RGB, dựng lại bằng chính hàm `build_heldout_rgb_test_set()` của nhóm (nhánh `st-hybrid-eps0-followup`, seed 42). Kết quả khớp đúng report của nhóm: 418 ảnh có tay và 27 ảnh nền.
- 374 ảnh webcam trong `test.csv`, gồm 368 ảnh có tay và 6 ảnh `nothing`
- 23 ảnh webcam MediaPipe bỏ sót (lấy 20%), 20 ảnh nền webcam, 28 ảnh `asl_alphabet_test` của Kaggle
- Tổng theo thành viên: Bảo 136, Đạt 104, Khải 63, Việt 58, Tiến 56; Kaggle 28

**Checkpoint:** `best.pt` của Auto V3, SHA256 `c91c5102…de1a2`.
**Cách dự đoán:**
- imgsz 320, iou 0.7, lấy box tin cậy nhất.
- **`rect=False`**: đệm ảnh thành hình vuông 320×320, giống lúc train và lúc chọn ngưỡng trên val/test.
- Ngưỡng chính conf = 0.15, đã chọn trên val từ trước, không chỉnh theo E3.

> Bản chạy đầu dùng mặc định của ultralytics khi đoán từng ảnh (đệm chữ nhật 320×192 cho ảnh webcam 1280×720). Cách đó cho 88,76% và làm Việt tụt xuống 62,5%, nên đã bỏ. Với đệm vuông, 368 ảnh webcam cho đúng 90,76%, khớp từng ảnh với lần chạy test 12.211.

## Kiểm tra rò rỉ (SHA256)
- Ảnh webcam của 5 thành viên: **0 ảnh** nằm trong train/val của V3.
- 8 ảnh Kaggle `*_test.jpg` trùng y hệt `X1.jpg`: I, K, L, W nằm trong train; B, G, T, Y nằm trong val. Đã báo thêm kết quả trên tập sạch (bỏ 8 ảnh này).

## Kết quả (28 lớp, 418 ảnh có tay và 27 ảnh nền)

| Mô hình | Acc (%) | Wilson 95% | Không nhận ra | Acc trên ảnh nhận ra | Macro F1 | BG FPR |
|---|---|---|---|---|---|---|
| LandmarkMLP (bafc4548)* | 73,92 | 69,51–77,90 | 6,22% | 78,83 | 75,41 | 22,22% |
| ST-Hybrid (66fef8ef)* | 75,12 | 70,76–79,02 | 6,22% | 80,10 | 77,07 | 14,81% |
| **YOLO Auto V3, conf 0.15** | **90,19** | 86,96–92,69 | 1,67% | 91,73 | 90,68 | **0,00%** |
| YOLO Auto V3, conf 0.25 | 89,23 | 85,90–91,86 | 3,59% | 92,56 | 90,45 | 0,00% |
| YOLO Auto V3, conf 0.05 | 90,67 | 87,50–93,10 | 0,48% | 91,11 | 90,66 | 14,81% |

\* Lấy từ report của nhóm (`unified_3model_image_test.json`), không chạy lại.

**Tập sạch (410 ảnh có tay):** 90,00%.

**Theo nguồn ảnh (conf 0.15):**
- Webcam trong `test.csv`: 90,76% (368 ảnh)
- Ảnh MediaPipe bỏ sót: 69,57% (23 ảnh)
- Kaggle test: 100% (27 ảnh)

**Theo thành viên, 368 ảnh webcam trong `test.csv`:**

| Thành viên | YOLO V3 | MLP* | ST-Hybrid* |
|---|---|---|---|
| Bảo | 92,45% | 78,30% | 81,13% |
| Đạt | 94,95% | 78,79% | 89,90% |
| Khải | 95,24% | 69,84% | 71,43% |
| Tiến | 82,14% | 89,29% | 76,79% |
| Việt | 81,82% | 70,45% | 63,64% |
| **Tổng** | **90,76%** | 77,72% | 79,08% |

\* Số MLP và ST-Hybrid lấy từ slide Dự phòng A.

## McNemar (`scripts/mcnemar_v3_vs_landmark.py`)

| Cặp so sánh | Số mẫu | Acc | n10 / n01 | p |
|---|---|---|---|---|
| MLP vs YOLO V3 | 12.211 | 97,76 vs 99,71 | 22 / 260 | 3e-45 |
| ST-Hybrid vs YOLO V3 | 12.211 | 97,94 vs 99,71 | 18 / 234 | 9e-42 |
| ST-Hybrid ε=0 vs YOLO V3 | 12.211 | 97,99 vs 99,71 | 20 / 230 | 7e-40 |
| MLP vs YOLO V3 (webcam) | 368 | 77,72 vs 90,76 | 21 / 69 | 7e-07 |
| ST-Hybrid vs YOLO V3 (webcam) | 368 | 79,08 vs 90,76 | 17 / 60 | 2e-06 |

E3 445 ảnh: report của nhóm không lưu dự đoán từng ảnh nên chưa có McNemar.

## Lưu ý
- Cả 5 thành viên đều có ảnh trong train của V3 (split chia theo thành viên × nhãn), nên đây không phải test trên người ký chưa từng thấy.
- 23 ảnh MediaPipe bỏ sót gần như chắc chắn là NO_DETECTION với MLP/ST, nên YOLO có lợi ở phần này.
- Macro F1 trên tập Kaggle bị kéo xuống vì tập này thiếu 1 lớp.

**Tái lập:** `.venv\Scripts\python.exe scripts\eval_e3_auto_v3.py`
