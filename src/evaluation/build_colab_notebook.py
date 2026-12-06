#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates the self-contained Google Colab Notebook:
- `staticsl/notebooks/Phase2_Colab_Training_Ablation_Unified_Eval.ipynb`
- `phase2_outputs/Phase2_Colab_Training_Ablation_Unified_Eval.ipynb`

Integrates all 3 GitHub repositories:
1. MLP Repo: https://github.com/hoang-viet-031005/hand_gesture.git
2. ST-Hybrid Repo: https://github.com/Khai810/staticsl.git
3. YOLO11n Auto V2 Branch: https://github.com/Khai810/staticsl/tree/codex/bao-yolo11n-auto-v2-20261114

Supports:
- Full GPU training on Google Colab for Model 1 (LandmarkMLP), Model 2 (Optimized ST-Hybrid),
  5-Config Controlled Ablation, 5-Fold LOSO, and Model 3 (YOLOv11n Auto V2).
- Automatic self-contained unpacking of all Phase 2 evaluation/ablation/LOSO/verification
  modules so uploading ONLY the `.ipynb` file to fresh Google Colab works 100% out of the box.
- Automated verification suite (`verify_phase2_deliverables.py`).
"""

import base64
import json
import os
import shutil
import zlib
from pathlib import Path
from typing import Dict, List

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
HAND_GESTURE_DIR = PHASE2_ROOT / "hand_gesture"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"


def _lines(text: str) -> List[str]:
    lines = text.strip("\n").splitlines(keepends=True)
    return lines


def md_cell(text: str) -> Dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def code_cell(code: str) -> Dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def build_embedded_bundle_b64() -> str:
    """Packs Phase 2 scripts & upgraded modules into a compact zlib+base64 JSON payload."""
    files_to_embed = {
        "staticsl/src/models/st_hybrid.py": STATICSL_DIR / "src" / "models" / "st_hybrid.py",
        "staticsl/src/evaluation/phase2_task1_1_unified_eval.py": STATICSL_DIR / "src" / "evaluation" / "phase2_task1_1_unified_eval.py",
        "staticsl/src/evaluation/phase2_task1_2_risk_coverage_ece.py": STATICSL_DIR / "src" / "evaluation" / "phase2_task1_2_risk_coverage_ece.py",
        "staticsl/src/evaluation/phase2_task1_3_cpu_benchmark_and_app.py": STATICSL_DIR / "src" / "evaluation" / "phase2_task1_3_cpu_benchmark_and_app.py",
        "staticsl/src/evaluation/phase2_task1_4_fix_figures.py": STATICSL_DIR / "src" / "evaluation" / "phase2_task1_4_fix_figures.py",
        "staticsl/src/evaluation/phase2_task2_1_unified_image_and_loso.py": STATICSL_DIR / "src" / "evaluation" / "phase2_task2_1_unified_image_and_loso.py",
        "staticsl/src/evaluation/phase2_task2_2_controlled_ablation.py": STATICSL_DIR / "src" / "evaluation" / "phase2_task2_2_controlled_ablation.py",
        "staticsl/src/evaluation/verify_phase2_deliverables.py": STATICSL_DIR / "src" / "evaluation" / "verify_phase2_deliverables.py",
        "hand_gesture/app_camera.py": HAND_GESTURE_DIR / "app_camera.py",
    }
    payload = {}
    for rel_key, p in files_to_embed.items():
        payload[rel_key] = p.read_text(encoding="utf-8")
    raw_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    comp = zlib.compress(raw_bytes, level=9)
    return base64.b64encode(comp).decode("ascii")


def build_notebook() -> Dict:
    bundle_b64 = build_embedded_bundle_b64()
    # Wrap base64 into 100-char lines for neat readability in notebook source
    wrapped_b64 = "\n".join(bundle_b64[i : i + 100] for i in range(0, len(bundle_b64), 100))

    cells = [
        md_cell(
            """# 🚀 StaticSL Phase 2 — Huấn Luyện End-to-End, Controlled Ablation, LOSO & Đánh Giá Thống Nhất 3 Mô Hình trên Google Colab

Notebook tự hành (self-contained) tích hợp trực tiếp **cả 3 kho mã nguồn GitHub của Nhóm 10**:
1. **Model 1 — LandmarkMLP**: `https://github.com/hoang-viet-031005/hand_gesture.git`
2. **Model 2 — Optimized ST-Hybrid**: `https://github.com/Khai810/staticsl.git`
3. **Model 3 — YOLOv11n Auto V2**: `https://github.com/Khai810/staticsl/tree/codex/bao-yolo11n-auto-v2-20261114`

### Các nhiệm vụ thực thi tự động trong Notebook này (`KE_HOACH_BO_SUNG_GIAI_DOAN_2.md`):
- **Huấn luyện trên GPU Colab (T4 / L4 / A100)**: Hỗ trợ train lại từ đầu Model 1 (`LandmarkMLP`), Model 2 (`Optimized ST-Hybrid`), Model 3 (`YOLOv11n Auto V2`), 5 cấu hình `Controlled Ablation` và 5-Fold `LOSO`.
- **Việc 1.1**: Khóa 1 checkpoint `model1_mlp_best.pth` duy nhất (`bafc4548`), khôi phục `val.csv` đầy đủ (`18.323` mẫu), đánh giá thống nhất trên đúng **12.211 mẫu test (28 lớp có bàn tay)**, phân rã 5 thành viên webcam (`368` mẫu) và kiểm định **McNemar 2×2**.
- **Việc 1.2**: Quét **Risk–Coverage tại cùng mức Độ phủ** `[100%, 98%, 96%, 95%, 90%, 85%, 80%]`, tính **AURC**, **ECE (15 bins)**, **Brier Score** và xuất 2 biểu đồ 300 DPI.
- **Việc 1.3**: Xuất `ST-Hybrid` sang **TFLite (XNNPACK)** & **TorchScript JIT**, đo độ trễ End-to-End thực tế qua `N = 500` khung hình (640×480, warm-up 50) và xuất ảnh giao diện + nhật ký kiểm thử đánh vần trực tiếp.
- **Việc 1.4**: Tái tạo 4 biểu đồ báo cáo chuẩn xuất bản 300 DPI (Hình 3.1, 4.1, 4.3, 4.5) không đè nhãn + thu thập biểu đồ nhánh YOLO Auto V2.
- **Việc 2.1**: Đánh giá đối đầu 3 mô hình trên cùng tập ảnh RGB độc lập (giữ `NO_DETECTION` trong mẫu số + Background FPR + 3 cặp McNemar) & kiểm thử chéo **5-Fold Leave-One-Signer-Out (LOSO)** trên người ký hoàn toàn mới.
- **Việc 2.2**: Nghiên cứu loại trừ đơn yếu tố có kiểm soát (**True Controlled Ablation Study** — 5 cấu hình × 18 epochs, `seed = 42`).
- **Bước Kiểm Tra Tự Động (`verify_phase2_deliverables.py`)**: Xác minh tự động toàn bộ đầu ra JSON, CSV, SHA256, số mẫu và độ phân giải 300 DPI của tất cả hình ảnh."""
        ),
        md_cell("## 1. Kiểm tra GPU & Cài đặt thư viện trên Google Colab"),
        code_cell(
            """import os
import platform
import subprocess
import sys
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
print(f"Running on Google Colab: {IN_COLAB} | Python: {platform.python_version()} | Platform: {platform.platform()}")

if IN_COLAB:
    # Giữ nguyên bộ PyTorch & TensorFlow CUDA sẵn có của Colab, chỉ cài thêm các gói nhẹ còn thiếu
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "mediapipe>=0.10.14",
        "ultralytics>=8.3.0",
        "statsmodels>=0.14.0",
        "onnxruntime>=1.17.0",
        "psutil",
        "pillow",
        "scikit-learn",
    ])

import torch
import tensorflow as tf
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:", torch.cuda.get_device_name(0))
print("TensorFlow:", tf.__version__, "| TF GPUs:", tf.config.list_physical_devices("GPU"))"""
        ),
        md_cell("## 2. Cấu hình Chế độ Chạy & Mount Google Drive (Tùy chọn)"),
        code_cell(
            """# ==============================================================================
# CẤU HÌNH CHẾ ĐỘ THỰC THI (Bật True các phần muốn train lại từ đầu trên Colab)
# ==============================================================================
MOUNT_GOOGLE_DRIVE       = False   # Đặt True nếu muốn đọc bundle YOLO Auto V2 từ Drive hoặc sao lưu kết quả sang Drive
DRIVE_EXPORT_DIR         = "/content/drive/MyDrive/StaticSL_Phase2_Outputs"
DRIVE_YOLO_AUTO_V2_CKPT  = "/content/drive/MyDrive/ASL_YOLO11n/runs/20261114T065750Z_baseline_d5cb4953/checkpoints/best_macro_f1.pt"

# Mặc định giữ False cho MLP & ST-Hybrid để bảo toàn đúng checkpoint đã khóa (bafc4548 & 66fef8ef) khi chấm Việc 1.1–1.4.
# Đổi sang True nếu bạn muốn huấn luyện lại từ đầu trên GPU Colab!
RUN_TRAIN_MLP_FROM_SCRATCH       = False
RUN_TRAIN_ST_HYBRID_FROM_SCRATCH = False
RUN_TRAIN_YOLO_AUTO_V2           = False   # Huấn luyện YOLOv11n Auto V2 (50 epochs trên T4 ~ 1h55m, hoặc smoke test 2 epochs)
YOLO_TRAIN_MODE                  = "smoke" # "smoke" (kiểm thử nhanh) hoặc "baseline" (50 epochs chuẩn Auto V2)

# Các thí nghiệm Giai đoạn 2
RUN_CONTROLLED_ABLATION          = True    # Việc 2.2: 5 cấu hình ST-Hybrid × 18 epochs (~1 phút trên GPU T4!)
ABLATION_EPOCHS                  = 18
RUN_UNIFIED_RGB_AND_LOSO         = True    # Việc 2.1: Tập ảnh RGB chung 3 mô hình + 5-Fold LOSO (~45 giây trên GPU T4!)

if IN_COLAB and MOUNT_GOOGLE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")"""
        ),
        md_cell("## 3. Clone 3 Kho GitHub & Đồng Bộ Module Giai Đoạn 2 Tự Hành"),
        code_cell(
            f'''import base64
import json
import os
import shutil
import subprocess
import zlib
from pathlib import Path

# Tự động nhận diện nếu đang chạy sẵn trong workspace cục bộ hoặc tạo mới trên /content/staticsl_phase2 (Colab)
if IN_COLAB:
    PHASE2_ROOT = Path("/content/staticsl_phase2")
else:
    local_candidate = Path.cwd().resolve()
    if (local_candidate / "staticsl").exists():
        PHASE2_ROOT = local_candidate
    elif local_candidate.name == "notebooks" and (local_candidate.parent.parent / "staticsl").exists():
        PHASE2_ROOT = local_candidate.parent.parent
    else:
        PHASE2_ROOT = Path("/tmp/staticsl_phase2")

PHASE2_ROOT.mkdir(parents=True, exist_ok=True)
os.environ["PHASE2_ROOT"] = str(PHASE2_ROOT)

HAND_GESTURE_DIR = PHASE2_ROOT / "hand_gesture"
STATICSL_DIR     = PHASE2_ROOT / "staticsl"
STATICSL_YOLO_DIR = PHASE2_ROOT / "staticsl_yolo"
OUTPUT_DIR       = PHASE2_ROOT / "phase2_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def clone_if_missing(url: str, dest: Path, branch: str = None):
    if dest.exists() and (dest / ".git").exists():
        print(f"[✓] Repo đã tồn tại: {{dest}}")
        return
    cmd = ["git", "clone", "--depth", "1"]
    if branch:
        cmd += ["--branch", branch, "--single-branch"]
    cmd += [url, str(dest)]
    print(f"[*] Cloning {{url}}" + (f" (branch={{branch}})" if branch else "") + f" -> {{dest}} ...")
    subprocess.check_call(cmd)

clone_if_missing("https://github.com/hoang-viet-031005/hand_gesture.git", HAND_GESTURE_DIR)
clone_if_missing("https://github.com/Khai810/staticsl.git", STATICSL_DIR)
clone_if_missing("https://github.com/Khai810/staticsl.git", STATICSL_YOLO_DIR, branch="codex/bao-yolo11n-auto-v2-20261114")

# Giải nén tự động bộ script đánh giá/huấn luyện Giai đoạn 2 nếu repo clone từ GitHub chưa cập nhật
EMBEDDED_PHASE2_B64 = """
{wrapped_b64}
""".strip().replace("\\n", "")

embedded_files = json.loads(zlib.decompress(base64.b64decode(EMBEDDED_PHASE2_B64)).decode("utf-8"))
for rel_path, content in embedded_files.items():
    target_p = PHASE2_ROOT / rel_path
    if not target_p.exists() or IN_COLAB:
        target_p.parent.mkdir(parents=True, exist_ok=True)
        target_p.write_text(content, encoding="utf-8")

# Đồng bộ app_camera.py & app_gui.py sang staticsl để chụp giao diện HUD 5 màu
if (HAND_GESTURE_DIR / "app_camera.py").exists():
    shutil.copy2(HAND_GESTURE_DIR / "app_camera.py", STATICSL_DIR / "app_camera.py")
if (HAND_GESTURE_DIR / "app_gui.py").exists():
    shutil.copy2(HAND_GESTURE_DIR / "app_gui.py", STATICSL_DIR / "app_gui.py")

# Khôi phục val.csv đầy đủ (18.323 dòng) nếu bản trên Git bị cắt ngắn
val_csv = STATICSL_DIR / "data" / "hybrid_manifest" / "val.csv"
val_bak = STATICSL_DIR / "data" / "hybrid_manifest" / "val_backup_70_15_15.csv"
if val_bak.exists() and sum(1 for _ in open(val_csv, encoding="utf-8")) < sum(1 for _ in open(val_bak, encoding="utf-8")):
    shutil.copy2(val_bak, val_csv)
    print("[✓] Đã khôi phục val.csv đầy đủ 18.323 mẫu từ val_backup_70_15_15.csv")

# Đồng bộ manifest chuẩn 5/3/2 sang hand_gesture để nếu train lại MLP sẽ dùng đúng 100% tập chia
hg_manifest_dir = HAND_GESTURE_DIR / "data" / "hybrid_manifest"
if hg_manifest_dir.exists():
    for fn in ("train.csv", "val.csv", "test.csv"):
        shutil.copy2(STATICSL_DIR / "data" / "hybrid_manifest" / fn, hg_manifest_dir / fn)

print(f"[✓] Khởi tạo hoàn tất không gian làm việc tại: {{PHASE2_ROOT}}")'''
        ),
        md_cell(
            """## 4. (Tùy chọn) Huấn luyện từ đầu cả 3 Mô Hình trên GPU Google Colab
- **Model 1 (`LandmarkMLP`)**: Chạy `python -m src.models.model1_mlp.train` trong `hand_gesture` (Lật gương ×2 + Augmentation xoay/tỷ lệ/nhiễu on-the-fly + `StandardScaler`).
- **Model 2 (`Optimized ST-Hybrid`)**: Chạy `python -m src.training.train_optimized` trong `staticsl` (`normalize_12_9` + `AdamW` + `CosineDecay` + `LabelSmoothing=0.05`).
- **Model 3 (`YOLOv11n Auto V2`)**: Chạy `scripts/train_release.py` trong nhánh `codex/bao-yolo11n-auto-v2-20261114` (`src/models/model3_yolov11`)."""
        ),
        code_cell(
            """# --- 4.1 Huấn luyện Model 1: LandmarkMLP (nếu bật RUN_TRAIN_MLP_FROM_SCRATCH = True) ---
if RUN_TRAIN_MLP_FROM_SCRATCH:
    print("🚀 Đang huấn luyện lại Model 1 (LandmarkMLP) trên tập Hybrid 5/3/2...")
    subprocess.check_call([sys.executable, "-m", "src.models.model1_mlp.train"], cwd=str(HAND_GESTURE_DIR))
else:
    print("ℹ️ Giữ nguyên checkpoint LandmarkMLP đã khóa (SHA256: bafc4548...) để đối sánh chuẩn.")

# --- 4.2 Huấn luyện Model 2: Optimized ST-Hybrid (nếu bật RUN_TRAIN_ST_HYBRID_FROM_SCRATCH = True) ---
if RUN_TRAIN_ST_HYBRID_FROM_SCRATCH:
    print("🚀 Đang huấn luyện lại Model 2 (Optimized ST-Hybrid) trên GPU...")
    subprocess.check_call([sys.executable, "-m", "src.training.train_optimized"], cwd=str(STATICSL_DIR))
else:
    print("ℹ️ Giữ nguyên checkpoint Optimized ST-Hybrid đã khóa (SHA256: 66fef8ef...) để đối sánh chuẩn.")

# --- 4.3 Huấn luyện Model 3: YOLOv11n Auto V2 (nếu bật RUN_TRAIN_YOLO_AUTO_V2 = True) ---
if RUN_TRAIN_YOLO_AUTO_V2:
    yolo_mod_dir = STATICSL_YOLO_DIR / "src" / "models" / "model3_yolov11"
    print(f"🚀 Kiểm tra preflight & huấn luyện YOLOv11n Auto V2 (mode={YOLO_TRAIN_MODE})...")
    subprocess.check_call([sys.executable, "scripts/train_release.py", "preflight", "--data-only"], cwd=str(yolo_mod_dir))
    subprocess.check_call([sys.executable, "scripts/train_release.py", "train", "--mode", YOLO_TRAIN_MODE], cwd=str(yolo_mod_dir))
else:
    print("ℹ️ Bỏ qua huấn luyện lại 50 epoch YOLOv11n Auto V2 (sử dụng checkpoint & kết quả đã xác minh).")"""
        ),
        md_cell("## 5. Việc 1.1 & Việc 1.2 — Đánh Giá Thống Nhất 12.211 Mẫu, Kiểm Định McNemar, Risk–Coverage Cùng Độ Phủ & Biểu Đồ ECE"),
        code_cell(
            """from IPython.display import Image as IPyImage, display

print("▶ Chạy Việc 1.1: Khóa checkpoint & đánh giá thống nhất trên 12.211 mẫu...")
subprocess.check_call([
    sys.executable,
    str(STATICSL_DIR / "src" / "evaluation" / "phase2_task1_1_unified_eval.py"),
])

print("\\n▶ Chạy Việc 1.2: Đường cong Risk–Coverage cùng Độ phủ, AURC, ECE (15 bins) & Brier Score...")
subprocess.check_call([
    sys.executable,
    str(STATICSL_DIR / "src" / "evaluation" / "phase2_task1_2_risk_coverage_ece.py"),
])

display(IPyImage(filename=str(OUTPUT_DIR / "fig_risk_coverage_equal_cov.png"), width=850))
display(IPyImage(filename=str(OUTPUT_DIR / "fig_reliability_diagram_ece.png"), width=850))"""
        ),
        md_cell("## 6. Việc 1.3 & Việc 1.4 — Đo Độ Trễ End-to-End CPU (500 Khung Hình), Xuất TFLite/JIT & Tái Tạo Bộ Biểu Đồ Chuẩn 300 DPI"),
        code_cell(
            """print("▶ Chạy Việc 1.3: Xuất ST-Hybrid TFLite/TorchScript JIT, đo độ trễ 500 khung hình CPU & kiểm thử ứng dụng...")
subprocess.check_call([
    sys.executable,
    str(STATICSL_DIR / "src" / "evaluation" / "phase2_task1_3_cpu_benchmark_and_app.py"),
])

print("\\n▶ Chạy Việc 1.4: Tái tạo 4 biểu đồ báo cáo (Hình 3.1, 4.1, 4.3, 4.5) 300 DPI & thu thập hình YOLO Auto V2...")
subprocess.check_call([
    sys.executable,
    str(STATICSL_DIR / "src" / "evaluation" / "phase2_task1_4_fix_figures.py"),
])

display(IPyImage(filename=str(OUTPUT_DIR / "fig_4_5_confusion_matrix_12211_normalized_fixed.png"), width=900))"""
        ),
        md_cell("## 7. Việc 2.2 — Nghiên Cứu Loại Trừ Đơn Yếu Tố Có Kiểm Soát (True Controlled Ablation Study — 5 Cấu Hình × 18 Epochs)"),
        code_cell(
            """if RUN_CONTROLLED_ABLATION:
    print(f"▶ Chạy Việc 2.2: True Controlled Ablation Study (5 cấu hình × {ABLATION_EPOCHS} epochs)...")
    subprocess.check_call([
        sys.executable,
        str(STATICSL_DIR / "src" / "evaluation" / "phase2_task2_2_controlled_ablation.py"),
        "--epochs", str(ABLATION_EPOCHS),
        "--batch_size", "256",
    ])
    display(IPyImage(filename=str(OUTPUT_DIR / "fig_ablation_controlled.png"), width=900))"""
        ),
        md_cell("## 8. Việc 2.1 — Tập Ảnh RGB Kiểm Thử Chung 3 Mô Hình & Kiểm Thử Chéo 5-Fold Leave-One-Signer-Out (LOSO)"),
        code_cell(
            """if RUN_UNIFIED_RGB_AND_LOSO:
    yolo_ckpt_to_use = STATICSL_DIR / "checkpoints" / "model_yolo11n_best.pt"
    if Path(DRIVE_YOLO_AUTO_V2_CKPT).exists():
        yolo_ckpt_to_use = Path(DRIVE_YOLO_AUTO_V2_CKPT)
        print(f"[✓] Phát hiện checkpoint YOLO11n Auto V2 29 lớp trên Google Drive: {yolo_ckpt_to_use}")

    print("▶ Chạy Việc 2.1: Đánh giá chung 3 mô hình trên ảnh RGB (kèm NO_DETECTION & BG FPR) + 5-Fold LOSO...")
    subprocess.check_call([
        sys.executable,
        str(STATICSL_DIR / "src" / "evaluation" / "phase2_task2_1_unified_image_and_loso.py"),
        "--yolo_ckpt", str(yolo_ckpt_to_use),
    ])"""
        ),
        md_cell("## 9. Kiểm Tra Tự Động Toàn Bộ Kết Quả (`verify_phase2_deliverables.py`) & Sao Lưu Google Drive"),
        code_cell(
            """import pandas as pd

print("▶ Chạy Bộ Kiểm Tra Tự Động đối chiếu toàn bộ yêu cầu KE_HOACH_BO_SUNG_GIAI_DOAN_2.md...")
subprocess.check_call([
    sys.executable,
    str(STATICSL_DIR / "src" / "evaluation" / "verify_phase2_deliverables.py"),
])

ver_report = json.loads((OUTPUT_DIR / "verification_report.json").read_text(encoding="utf-8"))
df_ver = pd.DataFrame(ver_report["checks"])
display(df_ver)

if IN_COLAB and MOUNT_GOOGLE_DRIVE:
    dst = Path(DRIVE_EXPORT_DIR)
    dst.mkdir(parents=True, exist_ok=True)
    for item in OUTPUT_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, dst / item.name)
    print(f"[✓] Đã sao lưu toàn bộ tệp kết quả Giai đoạn 2 sang Google Drive: {dst}")"""
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main():
    nb = build_notebook()
    p_nb1 = STATICSL_DIR / "notebooks" / "Phase2_Colab_Training_Ablation_Unified_Eval.ipynb"
    p_nb2 = OUTPUT_DIR / "Phase2_Colab_Training_Ablation_Unified_Eval.ipynb"
    for p in (p_nb1, p_nb2):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[✓] Generated self-contained Colab notebook: {p_nb1} ({p_nb1.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
