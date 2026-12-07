# YOLOv11n Auto V3 (bộ chia 50/30/20 của nhóm)

Auto V3 train lại YOLOv11n trên **đúng bộ chia 50/30/20 mà LandmarkMLP và ST-Hybrid dùng** (`data/hybrid_manifest`, commit `318bbcef3`), nên ba mô hình giờ so được trên cùng tập test 12.211 ảnh có tay.

- Ảnh: 30.538 train / 18.323 val / 12.217 test (giữ nguyên ảnh và tập của `data/hybrid_manifest`)
- Hộp: min/max 21 landmark MediaPipe của nhóm, nới 15% mỗi phía
- Lớp `nothing`: file nhãn rỗng. Khi đánh giá, không phát hiện được gì thì tính là `nothing`
- Train: `yolo11n.pt`, 50 epoch, imgsz 320, batch 32, SGD lr0 0,01, AMP (Kaggle)
- Ngưỡng conf = **0,15**, chọn trên val rồi mới chạy test **một lần**

## Kết quả

| Tập | Ảnh | Accuracy | Macro F1 |
|---|---|---|---|
| Val (ảnh có tay) | 18.314 | 99,73% | 99,74% |
| **Test chung của nhóm (ảnh có tay)** | **12.211** | **99,71%** | **99,71%** |
| E3: 445 ảnh RGB (`build_heldout_rgb_test_set()`) | 418 có tay + 27 nền | 90,19% | 90,68% |

E3 trên 445 ảnh (conf 0,15): LandmarkMLP đạt 73,92%, ST-Hybrid đạt 75,12%, YOLO Auto V3 đạt 90,19%, và YOLO có tỉ lệ nhận nhầm ảnh nền (BG FPR) là 0%. Chi tiết, bao gồm kết quả theo từng thành viên và phần kiểm tra rò rỉ, nằm trong `reports/e3_445/SUMMARY_E3_AUTO_V3.md`.

Kiểm định McNemar trên 12.211 ảnh: V3 tốt hơn MLP (97,76%) và ST-Hybrid (97,94–97,99%) với p < 1e-39. Trên 368 ảnh webcam: V3 đạt 90,76%, MLP 77,72%, ST-Hybrid 79,08–79,89%. Số liệu trong `reports/test_12211/mcnemar_v3_vs_landmark.json`.

**Lưu ý:**
- E3 phải chạy với `rect=False` (đệm ảnh vuông 320×320, giống lúc train). Mặc định của ultralytics khi đoán từng ảnh là `rect=True`, chỉ cho 88,76%.
- 8 ảnh Kaggle `*_test.jpg` trùng y hệt `X1.jpg` trong train/val. Nếu bỏ 8 ảnh này, E3 đạt 90,00%.
- Train của Auto V2 có 1.353 ảnh thuộc tập test chung. Vì vậy chỉ dùng V3 để so với hai mô hình kia, không đem val của V2 so với val của V3.

## Checkpoint

`../checkpoints/yolo11n_auto_v3_team532_best.pt` (`best.pt` epoch 50), SHA256 `c91c5102c7274a816c4b6d54e3bc996b20b4a4e257c9e726f20cd3966c5de1a2`.

## Thư mục

```
scripts/
  build_auto_v3_team532.py   dựng dataset YOLO từ data/hybrid_manifest
  colab_build_auto_v3.py     bản dựng dataset cho Colab, từ data/samples.csv.gz
  kaggle_auto_v3.py          build + train + eval trên Kaggle (cách dùng: kaggle_cell.txt)
  eval_auto_v3.py            chọn conf trên val, rồi chạy test một lần
  eval_e3_auto_v3.py         E3 trên 445 ảnh RGB
  mcnemar_v3_vs_landmark.py  McNemar V3 với MLP / ST-Hybrid trên 12.211 ảnh
  finish_zip_auto_v3.py      tiện ích: ghi tiếp file zip dataset bị dừng giữa chừng
notebooks/04_asl_auto_v3_team532_training.ipynb   notebook train trên Colab
data/
  samples.csv.gz             danh sách 61.078 ảnh: split, nhãn, hộp
  summary.json               nguồn split (kèm SHA256 manifest), số ảnh theo lớp
  e3_manifest_445*.csv       danh sách 445 ảnh E3, kèm cờ kiểm tra trùng SHA256 với V3
reports/
  train_run/                 args.yaml, results.csv, đường cong, confusion; metrics_val.json, predictions_val.csv
  test_12211/                metrics_test.json, predictions_test.csv, mcnemar_v3_vs_landmark.json
  e3_445/                    SUMMARY_E3_AUTO_V3.md, metrics, 445 dự đoán
  figures/                   hình cho báo cáo (Hình 5.x)
  SUA_BAO_CAO_AUTO_V3.md, SUA_SLIDE_*.md   các chỗ cần sửa trong báo cáo / slide
```

Các đường dẫn mặc định trong `scripts/` tính từ thư mục project YOLO gốc của Bảo (có `data/`, `results/`, `exports/` và bản clone `staticsl/`). Khi chạy ở chỗ khác thì truyền đường dẫn qua tham số. Repo không kèm dataset (`*.zip`), ảnh, checkpoint resume hay `epoch*.pt`.
