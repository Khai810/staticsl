# Checkpoint YOLO11n Auto V2

`best_macro_f1.pt`: model ASL 29 lớp dùng cho inference, chọn theo Macro F1 trên validation.

- Run Colab: `20261114T065750Z_baseline_d5cb4953`, epoch 45/50 (Tesla T4)
- Validation (conf 0,25): Accuracy 98,26%, Macro F1 98,67% — chỉ là kết quả validation, chưa chạy final test
- SHA256: `512e24b594c2183913936d94b1b881b4ca7dd59d0a721989ac4a211e7b00cb88`
- Kích thước: 10.764.241 byte
- Bản gốc trên Drive: xem `../ARTIFACTS.json` (`selected_model`)

File `.pt` bị `YOLO/.gitignore` bỏ qua nên được thêm bằng `git add -f`. Không kèm checkpoint resume hay dataset.

# Checkpoint YOLO11n Auto V3 (bộ chia 50/30/20 của nhóm)

`yolo11n_auto_v3_team532_best.pt`: `best.pt` sau 50 epoch, train trên Kaggle với đúng `data/hybrid_manifest` 50/30/20 (30.538 / 18.323 / 12.217 ảnh).

- Ngưỡng conf 0,15 (chọn trên val). Test chung 12.211 ảnh có tay: Accuracy 99,71%, Macro F1 99,71%. E3 445 ảnh RGB: 90,19%
- SHA256: `c91c5102c7274a816c4b6d54e3bc996b20b4a4e257c9e726f20cd3966c5de1a2`
- Kích thước: 5.474.906 byte
- Code, notebook và báo cáo: `../auto_v3_team532/`
