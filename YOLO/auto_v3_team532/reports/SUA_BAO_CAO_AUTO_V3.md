# Các chỗ cần sửa trong báo cáo sau khi train YOLOv11n Auto V3

Đối chiếu với `StaticSL_v5_ban_copy_kich_ban_YOLO.docx`. Test đã chạy 1 lần (conf 0,15) — đã điền.

## 0. Số liệu đã xác nhận (nguồn: Kaggle log + `kaggle_output/auto_v3/`)

| Mục | Auto V2 (cũ) | Auto V3 (mới) |
|---|---|---|
| Bộ chia | riêng của YOLO: 9.042 train / 3.909 val, không có test | **bộ chung của nhóm 50/30/20**: 30.538 / 18.323 / 12.217 (`data/hybrid_manifest`, commit 318bbcef) |
| Ảnh có tay / nền (val) | 3.842 / 67 | 18.314 / 9 (`nothing`) |
| Ảnh có tay / nền (test) | — | 12.211 / 6 |
| Hộp | MediaPipe tự sinh (auto-label) trên ảnh Kaggle | min/max 21 landmark MediaPipe của nhóm, nới 15% mỗi phía; `nothing` = nhãn rỗng |
| Cấu hình | 50 epoch, imgsz 320, batch 16 | 50 epoch, imgsz 320, **batch 32, AMP**, SGD lr0 0,01, seed 42 |
| GPU / thời gian | Tesla T4, 7.177 s | Tesla T4 (Kaggle), 6.635 s (1,84 giờ) |
| Epoch chọn | 45 (theo Macro F1) | **50** (`best.pt` = epoch mAP50-95 cao nhất) |
| Val mAP50 / mAP50-95 | — | 0,988 / 0,761 |
| Val Precision / Recall (detect) | — | 0,985 / 0,983 |
| Ngưỡng conf | 0,25 | **0,15** (chọn trên val theo Macro F1 ảnh có tay) |
| Val Acc / Macro F1 (ảnh có tay) | 98,26% / 98,67% (3.842 ảnh) | **99,73% / 99,74%** (18.314 ảnh); 10 ảnh không phát hiện |
| **Test Acc / Macro F1 (12.211 ảnh có tay)** | — | **99,71% / 99,71%** (35 lỗi; 6 ảnh không phát hiện). Toàn 12.217: 99,71%; 6 ảnh `nothing` đúng 6/6 |
| SHA256 `best.pt` | 512e24b5… | `c91c5102c7274a816c4b6d54e3bc996b20b4a4e257c9e726f20cd3966c5de1a2` |

Lưu ý: batch 16 của V2 cần kiểm lại trong `YOLO/ARTIFACTS.json` trước khi ghi.

## 1. Thay đổi lớn nhất (nói trong thuyết trình)

- Trước: YOLO chỉ có số **val** trên tập riêng → không so được với MLP/ST-Hybrid.
- Nay: YOLO dùng **cùng ảnh, cùng bộ chia, cùng tập test 12.211 ảnh** với 2 nhánh kia → Bảng so sánh 3 mô hình được phép đặt cạnh nhau.
- Phát hiện kèm theo: train của Auto V2 chứa **1.353 ảnh thuộc tập test chung** của nhóm → V2 không được dùng để báo test chung. Nêu ngắn ở mục hạn chế/ghi chú.

## 2. Danh sách chỗ sửa theo mục

| # | Vị trí trong báo cáo | Hiện tại | Sửa thành |
|---|---|---|---|
| 1 | Mục lục 4.2.2, 4.3.3, 5.3; tên Bảng 5.4, Hình 5.3, 5.4, 5.6, 5.9 | "Auto V2" | "Auto V3" |
| 2 | Tóm tắt / Abstract | không có số YOLO trên test chung | thêm 1 câu: YOLOv11n Auto V3 đạt 99,71% / Macro F1 99,71% trên cùng 12.211 ảnh test |
| 3 | Bảng tập dữ liệu (dòng "Tập RGB YOLOv11n Auto V2 (Kaggle) – 9.042 train / 3.909 val") | 9.042 / 3.909 | "Tập Hybrid 50/30/20 dạng ảnh RGB – 30.538 / 18.323 / 12.217 (cùng ảnh với MLP, ST-Hybrid)" |
| 4 | Mục tiêu (dòng "≥ 97,5% trên ảnh dương … Auto V2") và bảng tự đánh giá mục tiêu ở Kết luận | đo trên Val | đo trên **Test 12.211 ảnh**: 99,71% → **đạt** |
| 5 | Bảng thí nghiệm (dòng E2: "YOLOv11n Auto V2 (Epoch 45) – Kaggle Auto-Box Val 3.909 ảnh") | Val 3.909 | "Auto V3 (Epoch 50) – Val 18.323 chọn ngưỡng, Test 12.217 báo kết quả" |
| 6 | 4.2.2 đoạn đầu + **Bảng 4.4** + ghi chú dưới bảng + lời nói "Dữ liệu train có 9.042 ảnh…" | 9.042 / 3.909, 8.870 + 172 nền | 30.538 / 18.323 / 12.217; nền = lớp `nothing` (nhãn rỗng); hộp lấy từ landmark nhóm nới 15% |
| 7 | 4.3.3 (Nhánh 3) – cấu hình train | batch, thời gian V2 | batch 32, AMP, Kaggle T4, 6.635 s; giữ nguyên các siêu tham số còn lại |
| 8 | Bảng khóa trọng số (dòng "Nhánh 3 (Auto V2) … 3.909 ảnh Val (E2)") + Phụ lục B (SHA256 512e24b5…) | V2 | V3, SHA256 `c91c5102…de1a2`, đánh giá Val 18.323 + Test 12.217 |
| 9 | **5.3 + Bảng 5.4** | Val 3.909, Ep 45, conf 0,25 / 0,05 | Cột Val (18.314 ảnh có tay, conf 0,15): 99,73% / 99,74%; **thêm cột Test** (12.211): 99,71% / 99,71%; mAP50 0,988, mAP50-95 0,761 |
| 10 | Lời nói 5.3 ("Tại epoch 45, ngưỡng 0,25, mô hình nhận đúng 98,26%…") và lời nói tổng kết ("chọn epoch 45 … 98,26% trong 3.842 ảnh") | V2 | "Epoch 50, ngưỡng 0,15 chọn trên val; trên test chung 12.211 ảnh đạt 99,71%" |
| 11 | Ghi chú "Chọn epoch 45 … epoch 49 tốt nhất theo mAP50-95" | V2 | V3: dùng `best.pt` = epoch 50 (mAP50-95 cao nhất); ngưỡng chọn trên val, test chạy 1 lần |
| 12 | Hình 5.3, 5.4 | đường cong V2 | thay bằng `results.png` của V3 và đường quét ngưỡng từ `metrics_val.json` |
| 13 | **Hình 5.6** ("… YOLOv11n Auto V2 trên 3.842 ảnh Val") | khác tập | F1 từng lớp của YOLO V3 **trên cùng 12.211 ảnh test** → so trực tiếp được |
| 14 | **Hình 5.9** + đoạn M-N + ghi chú "Cẩn trọng: số M-N của YOLO và của nhánh điểm mốc đo trên hai tập khác nhau" | V2, khác tập | ma trận nhầm lẫn V3 trên test 12.211; **bỏ câu cảnh báo khác tập**, giờ so M-N trực tiếp được |
| 15 | Bảng hạn chế/so sánh ("StaticSL — YOLOv11n V2 – 3.842 Kaggle Val") | V2 Val | V3 – Test 12.211 – 99,71% |
| 16 | Kết luận ("YOLOv11n V2 đạt M 100%, N 98,2% trên Kaggle Val …") | V2 Val | recall M, N của V3 trên test: M 100% (252 ảnh), N 98,56% (208 ảnh) |
| 17 | Phân công (Bảng A.2: "huấn luyện & đánh giá Nhánh 3 YOLOv11n Auto V2 (E2, E3)") | V2 | thêm "Auto V3 trên bộ chia chung" |

## 3. Chỗ KHÔNG sửa được / cần nói rõ

- **E3 (445 ảnh RGB, Bảng 5.5)**: chưa chạy lại với V3 vì chưa có danh sách 445 ảnh. Giữ nguyên V1 và ghi chú hiện có, **hoặc** xin nhóm trưởng file danh sách để chạy lại (khoảng 2 phút trên CPU).
- **FPS (Bảng 5.12, 58,91 FPS)**: đo trên Apple M1 Pro với V2. V3 cùng kiến trúc YOLOv11n, cùng imgsz 320 → tốc độ tương đương; ghi "kiến trúc giữ nguyên, không đo lại".
- **Phụ lục C (kiểm toán V1)**: giữ nguyên.
- **Hạn chế cần thêm 1 câu**: bộ chia 50/30/20 có cùng người ký ở cả train và test (giống MLP/ST-Hybrid), nên số test cao là kết quả cùng phân phối, không phải người lạ.

## 4. Tệp nguồn để trích dẫn

- `exports/auto_v3_team532/kaggle_output/auto_v3/metrics_val.json` — ngưỡng 0,15 + quét 19 ngưỡng
- `exports/auto_v3_team532/kaggle_output/auto_v3/runs/team532/results.csv`, `args.yaml`, `weights/best.pt`
- `exports/auto_v3_team532/test_eval/metrics_test.json` — kết quả test (đã chạy, n=12.211)
- Notebook Kaggle: https://www.kaggle.com/code/chipngo/notebooke428f8eb87 (Version 1)

## 5. Kết quả test Auto V3 (chạy 1 lần, conf 0,15) — so với 2 nhánh kia trên cùng 12.211 ảnh

| Mô hình | Accuracy | Ghi chú |
|---|---|---|
| LandmarkMLP | 97,72% | số trong báo cáo hiện tại |
| ST-Hybrid | 97,94% | số trong báo cáo hiện tại |
| **YOLOv11n Auto V3** | **99,71%** (Macro F1 99,71%) | 35 lỗi, trong đó 6 ảnh không phát hiện |

Lớp thấp nhất (recall): del 98,54% (206), N 98,56% (208), Q 99,26%, V 99,41%, A 99,53%. M = 100% (252).

Cách viết an toàn: "Trên cùng tập test 12.211 ảnh, YOLOv11n Auto V3 đạt 99,71%, cao hơn hai nhánh điểm mốc khoảng 1,8–2,0 điểm %. Lưu ý YOLO nhìn trực tiếp ảnh RGB nên không chịu lỗi của MediaPipe, và các ảnh cùng người ký/nền có trong train (bộ chia không tách người ký)." Không kết luận YOLO tổng quát tốt hơn với người lạ — chưa có LOSO/E3 cho V3.
