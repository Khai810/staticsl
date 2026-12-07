# Checkpoint YOLO11n Auto V2

`best_macro_f1.pt`: model ASL 29 lớp dùng cho inference, chọn theo Macro F1 trên validation.

- Run Colab: `20261114T065750Z_baseline_d5cb4953`, epoch 45/50 (Tesla T4)
- Validation (conf 0,25): Accuracy 98,26%, Macro F1 98,67% — chỉ là kết quả validation, chưa chạy final test
- SHA256: `512e24b594c2183913936d94b1b881b4ca7dd59d0a721989ac4a211e7b00cb88`
- Kích thước: 10.764.241 byte
- Bản gốc trên Drive: xem `../ARTIFACTS.json` (`selected_model`)

File `.pt` bị `YOLO/.gitignore` bỏ qua nên được thêm bằng `git add -f`. Không kèm checkpoint resume hay dataset.
