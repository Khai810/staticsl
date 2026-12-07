# Nội dung cần sửa trên slide: YOLO Auto V2 → Auto V3 và E3

**Deck:** `422000128801_DHKHMT19BTT_Nhom10_StaticSL_Final` trên Canva
**Người gửi:** Bảo (Nhánh 3: YOLO)
**Ngày:** 07/12/2026

**Lý do sửa:** Nhánh YOLO đã train lại thành **Auto V3**, dùng đúng bộ chia 50/30/20 của nhóm (30.538 / 18.323 / 12.217, cùng ảnh với MLP và ST-Hybrid). **E3 đã chạy lại với V3** trên đủ 445 ảnh của các thành viên.

Vì vậy:
- Mọi chỗ ghi "Auto V2" phải đổi thành "Auto V3".
- Mọi chỗ nói "E3 chưa chạy" phải bỏ.

Số slide dưới đây là số in ở góc phải dưới của slide.

---

## 1. Bảng tóm tắt chỗ cần sửa

| Slide | Sửa gì |
|---|---|
| **8** | Nhánh 3 → **YOLOv11n Auto V3 · 2,61 triệu tham số** |
| **9** | Ô YOLO: `13.797` → **`61.078`**, cùng ảnh và cùng split 50/30/20; hộp tay lấy từ landmark nới 15% |
| **12** | Đổi tiêu đề sang V3. Hộp tay lấy từ landmark (30.538 ảnh train). best.pt epoch 50, mAP50 0,988 / mAP50-95 0,761, ngưỡng 0,15 chọn trên val. Bỏ "weak box" và "Epoch 45" |
| **13** | Dòng E2 → **V3, 12.211 mẫu test chung**, trả lời RQ1 và RQ3. Dòng E3 ghi rõ 418 ảnh có tay + 27 nền |
| **20** | Viết lại cả slide vì giờ ba nhánh **cùng tập test**: 99,71% / Macro F1 99,71%, McNemar p < 10⁻³⁹, F1 M–N **99,80% · 99,03%** so với 88,6–92,2% của landmark. Bỏ câu "chỉ so để bổ sung" |
| **21** | Cột YOLO trong biểu đồ đổi sang số V3: Bảo 92,45 · Đạt 94,95 · Khải 95,24 · Tiến 82,14 · Việt 81,82. Ô webcam thêm 90,76%. Câu cuối bỏ "YOLO V1 84,62%", thay bằng **E3: V3 90,19% so với ST 75,12% và MLP 73,92%** |
| **22** | Giữ 58,91 FPS, ghi chú "đo với V2, V3 cùng kiến trúc" |
| **24** | Ô RQ3 → **90,19%** (E3); có thể thêm vào RQ1 "YOLO V3 99,71%, p < 10⁻³⁹" |
| **25** | Bỏ "E3 chưa chạy", thay bằng "YOLO chưa có LOSO; cùng người ký có trong train". Bỏ E3 khỏi "Ưu tiên gần nhất" |
| **Dự phòng A** | Thêm cột YOLO V3 theo thành viên |
| **Dự phòng B** | batch 32 + AMP, best.pt epoch 50, 6.635 giây T4 Kaggle |
| **Dự phòng C** | Thêm SHA256 `c91c5102` của checkpoint V3 |
| **Dự phòng E** | Viết lại câu hỏi "Vì sao không xếp hạng YOLO…" |

---

## 2. Chi tiết từng slide (câu chữ để dán)

### Slide 8: Phương pháp, ba nhánh
- `Nhánh 3 · YOLOv11n Auto V2 · ~2,59 triệu tham số` → **`Nhánh 3 · YOLOv11n Auto V3 · 2,61 triệu tham số`** (phần "ảnh RGB 320×320, không cần MediaPipe" giữ nguyên)

### Slide 9: Dữ liệu
- Ô "Ảnh RGB cho YOLO":
  - Số lớn: `13.797` → **`61.078`**
  - Dòng dưới: `ảnh huấn luyện; 3.909 ảnh kiểm định (3.842 dương + 67 nền)` → **`cùng ảnh, cùng bộ chia 50/30/20 với hai nhánh điểm mốc; hộp tay lấy từ 21 điểm mốc, nới 15%`**
- Câu cuối "Ba tập train, val, test được kiểm chứng…": giữ nguyên.

### Slide 12: Mô hình YOLOv11n
- Tiêu đề → **`YOLOv11n Auto V3 nhìn thẳng vào pixel, không cần MediaPipe`**
- `Hộp tay sinh tự động · 13.797 ảnh Kaggle, khung bao weak box` → **`Hộp tay từ điểm mốc · min/max 21 điểm mốc của nhóm, nới 15%; 30.538 ảnh train`**
- `50 epoch, chọn Epoch 45 · Theo Macro F1 nhãn ảnh, không theo mAP` → **`50 epoch, dùng best.pt (epoch 50) · mAP50 0,988 · mAP50-95 0,761 trên val; ngưỡng conf 0,15 chọn trên val`**
- Câu cuối `Có thêm ảnh nền để mô hình học không vẽ hộp khi không có tay` → **`Ảnh nothing để nhãn rỗng: không có hộp thì trả về nothing`**

### Slide 13: Bảng E1–E8
- Dòng E2:
  - `Nhánh ảnh RGB YOLOv11n Auto V2 | 3.909 ảnh Kaggle | RQ3` → **`Nhánh ảnh RGB YOLOv11n Auto V3 | 12.211 mẫu test chung (ngưỡng chọn trên 18.323 val) | RQ1, RQ3`**
- Dòng E3: `445 ảnh held-out` → **`445 ảnh RGB held-out (418 có tay + 27 nền)`**

### Slide 20: Kết quả RQ3 (viết lại cả slide)
Trước đây ba nhánh đo trên các tập khác nhau. Nay đã cùng tập test, nên so sánh trực tiếp được.
- Tiêu đề: **`Trên cùng 12.211 mẫu test, ảnh RGB vượt điểm mốc có ý nghĩa thống kê`**
- Ô 1:
  - Hiện tại: `YOLOv11n · conf 0,25 / 98,26% / Macro F1 98,67%`
  - Sửa thành: **`YOLOv11n Auto V3 · conf 0,15 / 99,71% / Macro F1 99,71% · 35 lỗi`**
  - Dòng phụ: `MLP 97,76% · ST-Hybrid 97,94%`
- Ô 2:
  - Hiện tại: `Ảnh nền / 0 / 67`
  - Sửa thành: **`McNemar / p < 10⁻³⁹`**
  - Dòng phụ: `YOLO đúng mà MLP sai 260 mẫu, ngược lại 22 mẫu; so với ST-Hybrid là 234 và 18`
- Ô 3:
  - Hiện tại: `F1 cặp M–N (RGB) / 100% · 98,2%`
  - Sửa thành: **`99,80% · 99,03%`**
  - Dòng phụ: `so với 88,6–92,2% của điểm mốc, cùng tập test`
- Câu cuối: `Ba nhánh đánh giá trên các tập khác nhau: chỉ so để bổ sung…` → **`Cùng ảnh, cùng bộ chia; lưu ý 12.211 mẫu chỉ gồm ảnh MediaPipe đã bắt được tay, và cùng người ký có mặt trong train`**

### Slide 21: Từ phòng lab sang người ký mới
- Biểu đồ theo thành viên (368 ảnh webcam): thay cột YOLO (xanh lá) bằng số V3. Hai cột MLP và ST-Hybrid giữ nguyên.

| Thành viên | Bảo | Đạt | Khải | Tiến | Việt | Tổng |
|---|---|---|---|---|---|---|
| YOLO V3 (%) | 92,45 | 94,95 | 95,24 | 82,14 | 81,82 | 90,76 |

- Ô "Webcam 368 mẫu": `77,72% · 79,08%` → **`77,72% · 79,08% · 90,76%`**, tiêu đề ô `(MLP · ST-Hybrid · YOLO V3)`
- Câu cuối: `… MediaPipe bỏ sót 6,04%, còn YOLO V1 nền đen bỏ sót 84,62%` → **`E3, 445 ảnh RGB: YOLO V3 đạt 90,19%, so với ST-Hybrid 75,12% và MLP 73,92%; YOLO bỏ sót 1,67%, MediaPipe bỏ sót 6,22%`**
- Có thể thêm bảng E3 (vào slide này hoặc làm slide mới 21b):

| Mô hình | Accuracy | Wilson 95% | Bỏ sót | Macro F1 | Báo giả trên nền |
|---|---|---|---|---|---|
| LandmarkMLP | 73,92% | 69,5–77,9 | 6,22% | 75,41 | 22,22% |
| ST-Hybrid | 75,12% | 70,8–79,0 | 6,22% | 77,07 | 14,81% |
| YOLO Auto V3 | **90,19%** | 87,0–92,7 | 1,67% | 90,68 | **0%** |

### Slide 22: RQ4, độ trễ
- `MLP 56,68 · YOLOv11n 58,91`: giữ số, thêm chú thích nhỏ **`YOLO đo với V2; V3 cùng kiến trúc và imgsz 320, không đo lại`**

### Slide 24: Kết luận
- Ô RQ3:
  - Số lớn `66–67%` → **`90,19%`**
  - Dòng mô tả → **`E3: YOLO V3 vượt hai nhánh điểm mốc (73,9–75,1%) trên cùng 445 ảnh RGB; LOSO của nhánh điểm mốc chỉ 66–67%`**
- Ô RQ1, có thể thêm: **`YOLO V3 99,71% trên cùng 12.211 mẫu, p < 10⁻³⁹`**

### Slide 25: Hạn chế và hướng phát triển
- Dòng `E3 chưa chạy với YOLO Auto V2 28 lớp | Chạy lại đủ ba nhánh trên cùng ảnh` → **`YOLO chưa có LOSO; cùng người ký có trong train | LOSO 5-fold cho YOLO, thu thêm người ký mới`**
- Thanh "Ưu tiên gần nhất": `chạy lại E3, LOSO, E7 với bản ε = 0…` → **`chạy LOSO, E7 với bản ε = 0 (4f88e422) và LOSO cho YOLO V3, rồi tích hợp vào app_gui.py`**

### Dự phòng A: Webcam theo từng thành viên
- Thêm cột **YOLO V3**: Bảo 92,45% · Đạt 94,95% · Khải 95,24% · Tiến 82,14% · Việt 81,82% · Tổng **90,76%**
- Có thể thêm chú thích: `McNemar YOLO V3 vs MLP p = 7×10⁻⁷; vs ST-Hybrid p = 2×10⁻⁶ (368 mẫu)`

### Dự phòng B: Cấu hình huấn luyện (cột YOLO)
| Dòng | Hiện tại (V2) | Sửa thành (V3) |
|---|---|---|
| Tiêu đề cột | YOLOv11n Auto V2 | **YOLOv11n Auto V3** |
| Bộ tối ưu | SGD, momentum 0,937 | SGD, lr0 0,01, momentum 0,937, wd 5×10⁻⁴ |
| Epoch / Batch | 50 / 8, imgsz 320 | **50 / 32, imgsz 320, AMP** |
| Chọn trọng số | Macro F1 (Epoch 45) | **best.pt (epoch 50, mAP50-95); ngưỡng 0,15 theo Macro F1 val** |
| Thời gian | 7.177 giây, Tesla T4 | **6.635 giây, Tesla T4 (Kaggle)** |

### Dự phòng C: Tái lập
- Thêm dòng: **`Checkpoint YOLO Auto V3 · SHA256 c91c5102`**
- `Huấn luyện YOLO · Tesla T4 (7.177 giây)` → **`Tesla T4 Kaggle (6.635 giây)`**

### Dự phòng E: Câu hỏi thường gặp
- Câu hỏi "Vì sao không xếp hạng YOLO với hai nhánh điểm mốc?" → đổi thành **"YOLO V3 có thật sự tốt hơn hai nhánh điểm mốc?"**
- Câu trả lời:
  > Trên cùng 12.211 mẫu: 99,71% so với 97,76–97,94%, McNemar p < 10⁻³⁹. Trên E3: 90,19% so với 73,9–75,1%. Nhưng cùng người ký có trong train và YOLO chưa có LOSO, nên chưa kết luận cho người lạ.

---

## 3. Lưu ý khi thuyết trình (không cần đưa lên slide)
1. **Vì sao bỏ Auto V2:** train của V2 chứa 1.353 ảnh thuộc tập test chung của nhóm, nên không được dùng để báo kết quả trên test chung. V3 dùng đúng bộ chia của nhóm.
2. Tập 12.211 chỉ gồm ảnh mà MediaPipe đã bắt được tay. Điều này có lợi cho hai nhánh điểm mốc, nhưng YOLO vẫn hơn.
3. Trong E3 có 8 ảnh Kaggle test trùng y hệt ảnh trong train/val (lỗi có sẵn của bộ Kaggle, ảnh hưởng cả 3 nhánh). Bỏ 8 ảnh này thì YOLO V3 vẫn đạt 90,00%.
4. Ngưỡng conf 0,15 được chọn trên val trước khi chạy test và E3, không chỉnh theo kết quả test.
5. Chưa có McNemar trên E3 445 ảnh, vì kết quả E3 của MLP và ST-Hybrid không lưu dự đoán từng ảnh.
