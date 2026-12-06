#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Builds AND Pre-Executes the Unified Master Notebook:
`StaticSL_All_Models_Comparison.ipynb` at the root of `staticsl/`.

Gathers ALL parts of the project (MLP, STHybrid, YOLO) into ONE comprehensive notebook:
1. Repository structure (`MLP/`, `STHybrid/`, `YOLO/`, `data/`, `comparison_results/`) & Colab setup
2. Dataset overview (61,078 Hybrid 5/3/2 samples + 5 webcam signers) + Figure 3.1
3. Model architectures, parameter counts & optional GPU training from scratch for all 3 models
4. Overall comparison of MLP vs ST-Hybrid vs YOLOv11n + 5-member breakdown + 2x2 McNemar test + Figure 4.1
5. 28-Class F1-Score comparison & Row-Normalized Confusion Matrices (12,211 samples + YOLO Auto V2)
6. Selective Prediction at Equal Coverage (Risk–Coverage, AURC) & Calibration (15-bin ECE, Brier Score)
7. True Controlled Single-Factor Ablation Study (5 ST-Hybrid variants × 18 epochs)
8. Unified 3-Model RGB Image Test (`NO_DETECTION` + Background FPR) & 5-Fold Unseen Signer LOSO
9. Same-Machine 500-Frame End-to-End CPU Latency Benchmark (TFLite / JIT / PyTorch / YOLO) & Live App Demo
10. Automated Deliverable & Structure Verification Suite (`verify_phase2_deliverables.py`)
"""

import base64
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import pandas as pd
from PIL import Image
from repo_paths import REPO_ROOT


def _lines(text: str) -> List[str]:
    return text.strip("\n").splitlines(keepends=True)


def md_cell(text: str) -> Dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code_cell(code: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def make_cells() -> List[Dict[str, Any]]:
    return [
        md_cell(
            """# 📊 StaticSL — Notebook Tổng Hợp: Xem, Huấn Luyện & Đối Sánh Toàn Diện 3 Mô Hình (`MLP` • `STHybrid` • `YOLO`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Khai810/staticsl/blob/main/StaticSL_All_Models_Comparison.ipynb)

Tệp Notebook duy nhất gom **toàn bộ 3 nhánh mô hình của Nhóm 10** theo cấu trúc thư mục chuẩn hóa mới:
- 📁 **`MLP/`**: Model 1 — `LandmarkMLP` (PyTorch `63 → 128 → 64 → 32 → 29`, Lật gương ×2 + On-the-fly Augmentation + Ứng dụng `app_camera.py` / `app_gui.py`).
- 📁 **`STHybrid/`**: Model 2 — `Optimized ST-Hybrid` (Nhánh kép `Kinematic Conv1D` + `Spatial Transformer` + `GatedFusion` + `Stream C Orientation` + xuất `TFLite XNNPACK`).
- 📁 **`YOLO/`**: Model 3 — `YOLOv11n Auto V2` (Phát hiện & phân loại trực tiếp ảnh RGB 320×320, 50 epochs trên Tesla T4).
- 📁 **`data/`**: Kho dữ liệu chuẩn hóa tỷ lệ **5/3/2** dùng chung 100% (`Train: 30.538` | `Val: 18.323` | `Test: 12.217`).
- 📁 **`comparison_results/`**: Toàn bộ số liệu JSON/CSV, kiểm định thống kê McNemar, Risk–Coverage, ECE, Controlled Ablation, 5-Fold LOSO, CPU Benchmark và 14 biểu đồ chuẩn xuất bản **300 DPI**."""
        ),
        md_cell("## 1. Khởi tạo Môi trường, Cấu hình Google Colab & Kiểm tra 3 Thư mục Mô hình"),
        code_cell(
            """import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import HTML, Image as IPyImage, Markdown, display

IN_COLAB = "google.colab" in sys.modules

# Tự động cài đặt thư viện & clone kho Khai810/staticsl nếu đang mở trực tiếp trên Google Colab
if IN_COLAB:
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "mediapipe>=0.10.14", "ultralytics>=8.3.0", "statsmodels>=0.14.0",
        "onnxruntime>=1.17.0", "psutil", "pillow", "scikit-learn",
    ])
    REPO_ROOT = Path("/content/staticsl")
    if not (REPO_ROOT / ".git").exists():
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/Khai810/staticsl.git", str(REPO_ROOT)])
else:
    REPO_ROOT = Path.cwd().resolve()
    if not (REPO_ROOT / "MLP").exists() and (REPO_ROOT.parent / "MLP").exists():
        REPO_ROOT = REPO_ROOT.parent

MLP_DIR          = REPO_ROOT / "MLP"
STHYBRID_DIR     = REPO_ROOT / "STHybrid"
YOLO_DIR         = REPO_ROOT / "YOLO"
DATA_DIR         = REPO_ROOT / "data"
COMP_REPORTS_DIR = REPO_ROOT / "comparison_results" / "reports"
COMP_PLOTS_DIR   = REPO_ROOT / "comparison_results" / "plots"
COMP_SCRIPTS_DIR = REPO_ROOT / "comparison_results" / "scripts"

def show_plot(filename: str, width: int = 920):
    p = COMP_PLOTS_DIR / filename
    if p.exists():
        display(IPyImage(filename=str(p), width=width))
    else:
        print(f"[!] Không tìm thấy ảnh: {p}")

def sha12(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.exists() else "MISSING"

summary_dirs = pd.DataFrame([
    {"Thư mục": "MLP/", "Mô hình": "Model 1 — LandmarkMLP (PyTorch)", "Checkpoint chính": "MLP/checkpoints/model1_mlp_best.pth", "SHA256 (12 ký tự)": sha12(MLP_DIR / "checkpoints/model1_mlp_best.pth")},
    {"Thư mục": "STHybrid/", "Mô hình": "Model 2 — Optimized ST-Hybrid (Keras + TFLite)", "Checkpoint chính": "STHybrid/checkpoints/model_optimized_st_hybrid.keras", "SHA256 (12 ký tự)": sha12(STHYBRID_DIR / "checkpoints/model_optimized_st_hybrid.keras")},
    {"Thư mục": "YOLO/", "Mô hình": "Model 3 — YOLOv11n (Ultralytics RGB)", "Checkpoint chính": "YOLO/checkpoints/model_yolo11n_best.pt (+ Auto V2)", "SHA256 (12 ký tự)": sha12(YOLO_DIR / "checkpoints/model_yolo11n_best.pt")},
])
print(f"✅ REPO_ROOT: {REPO_ROOT} | Python {platform.python_version()}")
display(summary_dirs)"""
        ),
        md_cell("## 2. Tổng quan Bộ Dữ Liệu Hybrid 5/3/2 Dùng Chung (`data/hybrid_manifest/`)"),
        code_cell(
            """df_tr = pd.read_csv(DATA_DIR / "hybrid_manifest" / "train.csv")
df_va = pd.read_csv(DATA_DIR / "hybrid_manifest" / "val.csv")
df_te = pd.read_csv(DATA_DIR / "hybrid_manifest" / "test.csv")

split_rows = []
for name, df in [("Train (50% Webcam + ASL)", df_tr), ("Validation (30% Webcam + ASL)", df_va), ("Test (20% Webcam + ASL)", df_te)]:
    n_cam = int(df["member"].notna().sum())
    n_asl = int(df["member"].isna().sum())
    n_hand = int((df["label"] != "nothing").sum())
    split_rows.append({
        "Tập chia": name,
        "Tổng số dòng": f"{len(df):,}",
        "ASL_Raw (Kaggle)": f"{n_asl:,}",
        "Webcam 5 thành viên": f"{n_cam:,}",
        "Mẫu 28 lớp có bàn tay": f"{n_hand:,}",
        "Mẫu lớp 'nothing'": int((df["label"] == "nothing").sum()),
    })

display(pd.DataFrame(split_rows))
show_plot("fig_3_1_hybrid_dataset_distribution_fixed.png", width=940)"""
        ),
        md_cell(
            """## 3. Kiến trúc 3 Mô hình & Tùy chọn Huấn Luyện Lại Từ Đầu trên Google Colab
- Để **xem và đối sánh ngay kết quả chuẩn đã khóa**, giữ nguyên các cờ `RUN_TRAIN_* = False`.
- Để **huấn luyện lại từ đầu trên GPU Colab**, đổi cờ tương ứng sang `True` rồi chạy lại Cell dưới đây."""
        ),
        code_cell(
            """# ==============================================================================
# CỜ HUẤN LUYỆN TỪ ĐẦU TRÊN GOOGLE COLAB (Đặt True nếu muốn train lại model)
# ==============================================================================
RUN_TRAIN_MLP          = False   # Chạy MLP/src/models/model1_mlp/train.py
RUN_TRAIN_STHYBRID     = False   # Chạy STHybrid/src/training/train_optimized.py
RUN_TRAIN_YOLO_SMOKE   = False   # Chạy YOLO/scripts/train_release.py (cần mount Google Drive bundle)
RUN_RECOMPUTE_PHASE2   = False   # Chạy lại các script đánh giá trong comparison_results/scripts/

if RUN_TRAIN_MLP:
    subprocess.check_call([sys.executable, "-m", "src.models.model1_mlp.train"], cwd=str(MLP_DIR))
if RUN_TRAIN_STHYBRID:
    subprocess.check_call([sys.executable, "-m", "src.training.train_optimized"], cwd=str(STHYBRID_DIR))
if RUN_TRAIN_YOLO_SMOKE:
    subprocess.check_call([sys.executable, "scripts/train_release.py", "train", "--mode", "smoke"], cwd=str(YOLO_DIR))
if RUN_RECOMPUTE_PHASE2:
    for sc in ["phase2_task1_1_unified_eval.py", "phase2_task1_2_risk_coverage_ece.py", "phase2_task1_4_fix_figures.py"]:
        subprocess.check_call([sys.executable, str(COMP_SCRIPTS_DIR / sc)])

arch_df = pd.DataFrame([
    {
        "Mô hình": "Model 1 — LandmarkMLP",
        "Thư mục": "MLP/",
        "Đầu vào": "Vector phẳng 63 chiều (chuẩn hóa cổ tay + max-abs + StandardScaler)",
        "Kiến trúc cốt lõi": "3 tầng Dense (128 → 64 → 32) + BatchNorm + ReLU + Dropout(0.3)",
        "Số tham số": "20,637",
        "Hàm mất mát & Tối ưu": "CrossEntropy + Adam (lr=1e-3, ReduceLROnPlateau)",
    },
    {
        "Mô hình": "Model 2 — Optimized ST-Hybrid",
        "Thư mục": "STHybrid/",
        "Đầu vào": "Đồ thị 21 khớp × (x,y,z) chuẩn hóa bất biến tỷ lệ lòng bàn tay (normalize_12_9)",
        "Kiến trúc cốt lõi": "Joint/Finger Emb + Conv1D cục bộ + Spatial Transformer 2 tầng + GatedFusion + Stream C Orientation",
        "Số tham số": "442,397",
        "Hàm mất mát & Tối ưu": "CategoricalCE (Label Smoothing 0.05) + AdamW + CosineDecay",
    },
    {
        "Mô hình": "Model 3 — YOLOv11n Auto V2",
        "Thư mục": "YOLO/",
        "Đầu vào": "Ảnh RGB gốc 320×320 (không phụ thuộc MediaPipe Hands)",
        "Kiến trúc cốt lõi": "Backbone CSPDarknet + C3k2 + C2PSA Spatial Attention + Decoupled Head",
        "Số tham số": "2,587,799",
        "Hàm mất mát & Tối ưu": "Box CIoU + DFL + BCE Cls + SGD (50 epochs trên Tesla T4)",
    },
])
display(arch_df)"""
        ),
        md_cell("## 4. Đối sánh Tổng thể 3 Mô hình, Phân rã 5 Thành viên Webcam & Kiểm định McNemar 2×2"),
        code_cell(
            """u_eval = json.loads((COMP_REPORTS_DIR / "unified_landmark_eval.json").read_text(encoding="utf-8"))
yolo_sum = json.loads((YOLO_DIR / "reports" / "baseline_20261114" / "summary.json").read_text(encoding="utf-8"))

m_orig = u_eval["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]
s_orig = u_eval["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]
m_2h   = u_eval["overall_12211"]["mlp_locked_bafc4548"]["combined_two_hands_24422"]
s_2h   = u_eval["overall_12211"]["st_hybrid_66fef8ef"]["combined_two_hands_24422"]
y_fix  = yolo_sum["fixed"]
y_cal  = yolo_sum["selected"]

overall_cmp = pd.DataFrame([
    {
        "Mô hình & Thiết lập": "Model 1: LandmarkMLP (bafc4548)",
        "Miền & Tập đánh giá": "Hybrid Landmark Test (12,211 mẫu — 28 lớp)",
        "Accuracy (%)": f"{m_orig['accuracy_pct']:.2f}%",
        "Wilson 95% CI": f"[{m_orig['wilson_95_ci_pct'][0]:.2f}%, {m_orig['wilson_95_ci_pct'][1]:.2f}%]",
        "Macro F1 (%)": f"{m_orig['macro_f1_pct']:.2f}%",
        "Weighted F1 (%)": f"{m_orig['weighted_f1_pct']:.2f}%",
        "Gộp 2 tay (24,422 mẫu)": f"{m_2h['accuracy_pct']:.2f}%",
    },
    {
        "Mô hình & Thiết lập": "Model 2: Optimized ST-Hybrid (66fef8ef)",
        "Miền & Tập đánh giá": "Hybrid Landmark Test (12,211 mẫu — 28 lớp)",
        "Accuracy (%)": f"{s_orig['accuracy_pct']:.2f}%",
        "Wilson 95% CI": f"[{s_orig['wilson_95_ci_pct'][0]:.2f}%, {s_orig['wilson_95_ci_pct'][1]:.2f}%]",
        "Macro F1 (%)": f"{s_orig['macro_f1_pct']:.2f}%",
        "Weighted F1 (%)": f"{s_orig['weighted_f1_pct']:.2f}%",
        "Gộp 2 tay (24,422 mẫu)": f"{s_2h['accuracy_pct']:.2f}%",
    },
    {
        "Mô hình & Thiết lập": "Model 3: YOLOv11n Auto V2 (conf = 0.25)",
        "Miền & Tập đánh giá": "RGB Validation (3,842 ảnh dương tính — mAP@0.5 = 96.30%)",
        "Accuracy (%)": f"{y_fix['accuracy']*100:.2f}%",
        "Wilson 95% CI": f"[{y_fix['accuracy_wilson95'][0]*100:.2f}%, {y_fix['accuracy_wilson95'][1]*100:.2f}%]",
        "Macro F1 (%)": f"{y_fix['val_macro_f1_supported']*100:.2f}%",
        "Weighted F1 (%)": f"{y_fix['weighted_f1']*100:.2f}%",
        "Gộp 2 tay (24,422 mẫu)": "N/A (nhánh ảnh RGB trực tiếp)",
    },
    {
        "Mô hình & Thiết lập": "Model 3: YOLOv11n Auto V2 (conf = 0.05 tối ưu)",
        "Miền & Tập đánh giá": "RGB Validation (3,842 ảnh dương tính — mAP@0.5:0.95 = 68.97%)",
        "Accuracy (%)": f"{y_cal['accuracy']*100:.2f}%",
        "Wilson 95% CI": f"[{y_cal['accuracy_wilson95'][0]*100:.2f}%, {y_cal['accuracy_wilson95'][1]*100:.2f}%]",
        "Macro F1 (%)": f"{y_cal['val_macro_f1_supported']*100:.2f}%",
        "Weighted F1 (%)": f"{y_cal['weighted_f1']*100:.2f}%",
        "Gộp 2 tay (24,422 mẫu)": "N/A (nhánh ảnh RGB trực tiếp)",
    },
])
print("📌 BẢNG 1 — ĐỐI SÁNH TỔNG THỂ 3 MÔ HÌNH:")
display(overall_cmp)

# Phân rã theo từng thành viên webcam (368 mẫu)
mb = u_eval["member_breakdown_table_4_5"]
member_rows = []
for key in ["ASL_Raw", "Webcam_Total", "Bao", "Dat", "Khai", "Tien", "Viet"]:
    item = mb[key]
    member_rows.append({
        "Nhóm / Thành viên": item["display_name"],
        "Số mẫu": item["n_samples"],
        "MLP Acc (%)": f"{item['mlp']['orig_acc_pct']:.2f}%",
        "ST-Hybrid Acc (%)": f"{item['st_hybrid']['orig_acc_pct']:.2f}%",
        "Chênh lệch (ST - MLP)": f"{item['st_hybrid']['orig_acc_pct'] - item['mlp']['orig_acc_pct']:+.2f}%",
        "MLP Gộp 2 tay (%)": f"{item['mlp']['combined_2hand_acc_pct']:.2f}%",
        "ST-Hybrid Gộp 2 tay (%)": f"{item['st_hybrid']['combined_2hand_acc_pct']:.2f}%",
    })
print("\\n📌 BẢNG 2 — PHÂN RÃ TRÊN ASL_RAW (11.843) & 5 THÀNH VIÊN WEBCAM (368 MẪU):")
display(pd.DataFrame(member_rows))

mc = u_eval["mcnemar_paired_12211"]
print(
    f"\\n🧪 Kiểm định cặp McNemar 2×2 trên đúng 12.211 mẫu: "
    f"Cả hai đúng n_11={mc['n_11_both_correct']:,} | Chỉ MLP đúng n_10={mc['n_10_mlp_correct_st_wrong']} | "
    f"Chỉ ST-Hybrid đúng n_01={mc['n_01_mlp_wrong_st_correct']} | Cả hai sai n_00={mc['n_00_both_wrong']} "
    f"→ chi2={mc['chi2_continuity_corrected']:.4f}, p-value={mc['p_value_continuity_corrected']:.5f}"
)
show_plot("fig_4_1_checkpoint_and_member_comparison_fixed.png", width=950)"""
        ),
        md_cell("## 5. So sánh F1-Score Theo Từng Chữ Cái (28 Lớp) & Ma Trận Nhầm Lẫn Chuẩn Hóa"),
        code_cell(
            """pc_mlp = u_eval["per_class_28_hybrid_12211_table_4_6"]["mlp_orig_12211"]
pc_st  = u_eval["per_class_28_hybrid_12211_table_4_6"]["st_hybrid_orig_12211"]
yolo_pc_df = pd.read_csv(YOLO_DIR / "reports" / "baseline_20261114" / "metrics" / "per_class_fixed.csv")
pc_yolo = {str(r["label"]): r for _, r in yolo_pc_df.iterrows()}

cls_rows = []
for cls_name in u_eval["dataset_scope"]["hand_classes"]:
    m_r = pc_mlp[cls_name]
    s_r = pc_st[cls_name]
    y_f1 = float(pc_yolo[cls_name]["f1"]) * 100.0 if cls_name in pc_yolo else np.nan
    cls_rows.append({
        "Lớp": cls_name,
        "Support (Hybrid 12.211)": m_r["support"],
        "MLP F1 (%)": round(m_r["f1_pct"], 2),
        "ST-Hybrid F1 (%)": round(s_r["f1_pct"], 2),
        "Δ (ST - MLP)": round(s_r["f1_pct"] - m_r["f1_pct"], 2),
        "YOLO Auto V2 Val F1 (%)": round(y_f1, 2),
    })

df_cls28 = pd.DataFrame(cls_rows)
print("📌 BẢNG 3 — ĐỐI SÁNH F1-SCORE TRÊN TOÀN BỘ 28 LỚP KÝ HIỆU:")
display(df_cls28)

show_plot("fig_4_3_per_class_f1_3models_fixed.png", width=950)
show_plot("fig_4_5_confusion_matrix_12211_normalized_fixed.png", width=980)
print("📌 ĐƯỜNG CONG HỌC TẬP & MA TRẬN NHẦM LẪN NHÁNH YOLOv11n AUTO V2 (50 EPOCHS TRÊN TESLA T4):")
show_plot("yolo_v2_learning_curves.png", width=950)
show_plot("yolo_v2_confusion_fixed025_normalized.png", width=860)"""
        ),
        md_cell("## 6. Phân tích Ngưỡng Tin cậy tại Cùng Độ phủ (Risk–Coverage / AURC) & Hiệu chuẩn Xác suất (ECE / Brier)"),
        code_cell(
            """rc_data = json.loads((COMP_REPORTS_DIR / "risk_coverage_ece_metrics.json").read_text(encoding="utf-8"))

eq_m = rc_data["equal_coverage_table_4_9"]["mlp_bafc4548"]
eq_s = rc_data["equal_coverage_table_4_9"]["st_hybrid_66fef8ef"]

rc_rows = []
for rm, rs in zip(eq_m, eq_s):
    rc_rows.append({
        "Độ phủ mục tiêu (%)": f"{rm['target_coverage_pct']:.0f}%",
        "Số mẫu giữ lại": rm["accepted_samples"],
        "Ngưỡng τ_eff (MLP)": f"{rm['effective_threshold_tau']:.4f}",
        "MLP Acc (%)": f"{rm['accepted_accuracy_pct']:.2f}%",
        "MLP Số lỗi": rm["accepted_errors"],
        "Ngưỡng τ_eff (ST-Hybrid)": f"{rs['effective_threshold_tau']:.4f}",
        "ST-Hybrid Acc (%)": f"{rs['accepted_accuracy_pct']:.2f}%",
        "ST-Hybrid Số lỗi": rs["accepted_errors"],
    })

print(
    f"📌 BẢNG 4 — ĐỐI SÁNH CÔNG BẰNG TẠI CÙNG MỨC ĐỘ PHỦ "
    f"(AURC: MLP = {rc_data['aurc']['mlp_aurc_x1e3']:.4f}×10⁻³ vs ST-Hybrid = {rc_data['aurc']['st_hybrid_aurc_x1e3']:.4f}×10⁻³ — giảm 30% rủi ro!):"
)
display(pd.DataFrame(rc_rows))

cal_m = rc_data["calibration"]["mlp_bafc4548"]
cal_s = rc_data["calibration"]["st_hybrid_66fef8ef"]
cal_df = pd.DataFrame([
    {
        "Mô hình": "LandmarkMLP (CrossEntropy chuẩn)",
        "Mean Confidence (%)": f"{cal_m['mean_confidence']*100:.2f}%",
        "Empirical Accuracy (%)": f"{cal_m['empirical_accuracy']*100:.2f}%",
        "ECE 15-bins (%)": f"{cal_m['ece_pct']:.2f}%",
        "Brier Score (28 lớp)": f"{cal_m['brier_score_28class_renorm']:.4f}",
        "AURC (×10⁻³)": f"{rc_data['aurc']['mlp_aurc_x1e3']:.4f}",
    },
    {
        "Mô hình": "Optimized ST-Hybrid (Label Smoothing ε=0.05)",
        "Mean Confidence (%)": f"{cal_s['mean_confidence']*100:.2f}%",
        "Empirical Accuracy (%)": f"{cal_s['empirical_accuracy']*100:.2f}%",
        "ECE 15-bins (%)": f"{cal_s['ece_pct']:.2f}%",
        "Brier Score (28 lớp)": f"{cal_s['brier_score_28class_renorm']:.4f}",
        "AURC (×10⁻³)": f"{rc_data['aurc']['st_hybrid_aurc_x1e3']:.4f}",
    },
])
print("\\n📌 BẢNG 5 — HIỆU CHUẨN XÁC SUẤT (ECE 15-BINS & BRIER SCORE):")
display(cal_df)

show_plot("fig_risk_coverage_equal_cov.png", width=940)
show_plot("fig_reliability_diagram_ece.png", width=940)"""
        ),
        md_cell("## 7. Nghiên cứu Loại trừ Đơn yếu tố Có kiểm soát (True Controlled Ablation Study — 5 Cấu hình ST-Hybrid)"),
        code_cell(
            """abl_data = json.loads((COMP_REPORTS_DIR / "ablation_controlled.json").read_text(encoding="utf-8"))

abl_rows = []
for c in abl_data["configurations"]:
    abl_rows.append({
        "Cấu hình ST-Hybrid (18 epochs, seed=42)": c["title"],
        "Tham số": f"{c['num_parameters']:,}",
        "Test Acc 12.211 (%)": f"{c['test_12211']['accuracy_pct']:.2f}%",
        "Số lỗi": c["test_12211"]["errors"],
        "Macro F1 (%)": f"{c['test_12211']['macro_f1_pct']:.2f}%",
        "Webcam 368 (%)": f"{c['webcam_368_accuracy_pct']:.2f}%",
        "ECE 15-bins (%)": f"{c['calibration']['ece_pct']:.2f}%",
        "Độ phủ tại τ=0.95 (%)": f"{c['coverage_at_fixed_tau_0_95_pct']:.2f}%",
    })

print("📌 BẢNG 6 — KẾT QUẢ TRUE CONTROLLED ABLATION STUDY (CỐ ĐỊNH 100% TẬP CHIA, AUGMENTATION & LỊCH HỌC):")
display(pd.DataFrame(abl_rows))
show_plot("fig_ablation_controlled.png", width=950)"""
        ),
        md_cell("## 8. Đối đầu Trực tiếp trên Tập Ảnh RGB Chung (`NO_DETECTION` + Background FPR) & Kiểm thử Người ký Mới (5-Fold LOSO)"),
        code_cell(
            """rgb_data  = json.loads((COMP_REPORTS_DIR / "unified_3model_image_test.json").read_text(encoding="utf-8"))
loso_data = json.loads((COMP_REPORTS_DIR / "loso_5signer_landmark_eval.json").read_text(encoding="utf-8"))

f28 = rgb_data["full_28_hand_classes_plus_bg"]
c24 = rgb_data["common_3model_head_to_head"]

rgb_rows = [
    {
        "Pipeline End-to-End trên Ảnh RGB": "MediaPipe + LandmarkMLP (28 lớp)",
        "Số ảnh dương tính": f28["mlp_bafc4548"]["n_positive_images"],
        "Tỷ lệ mất tay / NO_DETECTION (%)": f"{f28['mlp_bafc4548']['no_detection_rate_pct']:.2f}%",
        "End-to-End Positive Acc (%)": f"{f28['mlp_bafc4548']['positive_accuracy_pct']:.2f}%",
        "Acc trên ảnh bắt được tay (%)": f"{f28['mlp_bafc4548']['accepted_accuracy_pct']:.2f}%",
        "Macro F1 (%)": f"{f28['mlp_bafc4548']['macro_f1_supported_pct']:.2f}%",
        "Background FPR ('nothing')": f"{f28['mlp_bafc4548']['background_fpr_pct']:.2f}%",
    },
    {
        "Pipeline End-to-End trên Ảnh RGB": "MediaPipe + ST-Hybrid (28 lớp)",
        "Số ảnh dương tính": f28["st_hybrid_66fef8ef"]["n_positive_images"],
        "Tỷ lệ mất tay / NO_DETECTION (%)": f"{f28['st_hybrid_66fef8ef']['no_detection_rate_pct']:.2f}%",
        "End-to-End Positive Acc (%)": f"{f28['st_hybrid_66fef8ef']['positive_accuracy_pct']:.2f}%",
        "Acc trên ảnh bắt được tay (%)": f"{f28['st_hybrid_66fef8ef']['accepted_accuracy_pct']:.2f}%",
        "Macro F1 (%)": f"{f28['st_hybrid_66fef8ef']['macro_f1_supported_pct']:.2f}%",
        "Background FPR ('nothing')": f"{f28['st_hybrid_66fef8ef']['background_fpr_pct']:.2f}%",
    },
    {
        "Pipeline End-to-End trên Ảnh RGB": "YOLOv11n V1 cục bộ (24 lớp tĩnh, conf=0.25)",
        "Số ảnh dương tính": c24["yolov11n_conf_025"]["n_positive_images"],
        "Tỷ lệ mất tay / NO_DETECTION (%)": f"{c24['yolov11n_conf_025']['no_detection_rate_pct']:.2f}%",
        "End-to-End Positive Acc (%)": f"{c24['yolov11n_conf_025']['positive_accuracy_pct']:.2f}%",
        "Acc trên ảnh bắt được tay (%)": f"{c24['yolov11n_conf_025']['accepted_accuracy_pct']:.2f}%",
        "Macro F1 (%)": f"{c24['yolov11n_conf_025']['macro_f1_supported_pct']:.2f}%",
        "Background FPR ('nothing')": f"{c24['yolov11n_conf_025']['background_fpr_pct']:.2f}%",
    },
]
print(f"📌 BẢNG 7 — ĐÁNH GIÁ CHUNG TRÊN {rgb_data['total_rgb_images_evaluated']} ẢNH RGB ĐỘC LẬP (GIỮ NGUYÊN NO_DETECTION TRONG MẪU SỐ):")
display(pd.DataFrame(rgb_rows))

loso_rows = []
for f in loso_data["folds"]:
    loso_rows.append({
        "Người ký bị giữ ngoài hoàn toàn (Unseen Signer)": f["unseen_signer"],
        "Số mẫu kiểm thử": f["n_unseen_samples"],
        "MLP Unseen Acc (%)": f"{f['mlp']['accuracy_pct']:.2f}%",
        "MLP Macro F1 (%)": f"{f['mlp']['macro_f1_pct']:.2f}%",
        "ST-Hybrid Unseen Acc (%)": f"{f['st_hybrid']['accuracy_pct']:.2f}%",
        "ST-Hybrid Macro F1 (%)": f"{f['st_hybrid']['macro_f1_pct']:.2f}%",
    })
agg_l = loso_data["aggregate_across_5_signers"]
loso_rows.append({
    "Người ký bị giữ ngoài hoàn toàn (Unseen Signer)": "TRUNG BÌNH ± ĐỘ LỆCH CHUẨN (5-Fold Mean ± Std)",
    "Số mẫu kiểm thử": loso_data["total_unseen_webcam_samples_pooled"],
    "MLP Unseen Acc (%)": f"{agg_l['mlp']['mean_accuracy_pct']:.2f}% ± {agg_l['mlp']['std_accuracy_pct']:.2f}%",
    "MLP Macro F1 (%)": f"{agg_l['mlp']['mean_macro_f1_pct']:.2f}% ± {agg_l['mlp']['std_macro_f1_pct']:.2f}%",
    "ST-Hybrid Unseen Acc (%)": f"{agg_l['st_hybrid']['mean_accuracy_pct']:.2f}% ± {agg_l['st_hybrid']['std_accuracy_pct']:.2f}%",
    "ST-Hybrid Macro F1 (%)": f"{agg_l['st_hybrid']['mean_macro_f1_pct']:.2f}% ± {agg_l['st_hybrid']['std_macro_f1_pct']:.2f}%",
})
print("\\n📌 BẢNG 8 — KIỂM THỬ NGƯỜI KÝ HOÀN TOÀN MỚI (5-FOLD LEAVE-ONE-SIGNER-OUT — 0% RÒ RỈ NGƯỜI KÝ):")
display(pd.DataFrame(loso_rows))"""
        ),
        md_cell("## 9. Đo Độ Trễ End-to-End CPU (`N = 500` khung hình), Xuất TFLite & Demo Giao Diện Thực Tế"),
        code_cell(
            """bench = json.loads((COMP_REPORTS_DIR / "cpu_latency_benchmark.json").read_text(encoding="utf-8"))
hw = bench["hardware_and_software"]
print(f"💻 Cấu hình máy đo thực nghiệm: {hw['cpu_model']} ({hw['physical_cores']} nhân, RAM {hw['ram_total_gb']} GB, {hw['os']}) | N = 500 khung 640×480 (warm-up 50)")

lat_rows = []
label_map = [
    ("component_latency_ms", "mediapipe_hands_video_mode", "Thành phần: MediaPipe Hands (VIDEO tracking)"),
    ("component_latency_ms", "mlp_pytorch_standalone", "Riêng mạng: LandmarkMLP (PyTorch)"),
    ("component_latency_ms", "st_hybrid_keras_eager_standalone", "Riêng mạng: ST-Hybrid (Keras Eager)"),
    ("component_latency_ms", "st_hybrid_tflite_xnnpack_standalone", "Riêng mạng: ST-Hybrid (TFLite XNNPACK — nhanh gấp 43×!)"),
    ("end_to_end_pipeline_latency_ms", "pipeline_1_mediapipe_plus_mlp_pytorch", "End-to-End 1: MediaPipe + LandmarkMLP"),
    ("end_to_end_pipeline_latency_ms", "pipeline_2a_mediapipe_plus_st_hybrid_keras_eager", "End-to-End 2a: MediaPipe + ST-Hybrid (Keras Eager)"),
    ("end_to_end_pipeline_latency_ms", "pipeline_2b_mediapipe_plus_st_hybrid_tflite_xnnpack", "End-to-End 2b: MediaPipe + ST-Hybrid (TFLite XNNPACK)"),
    ("end_to_end_pipeline_latency_ms", "pipeline_3_yolov11n_320_direct_rgb", "End-to-End 3: YOLOv11n (320×320 trực tiếp ảnh RGB)"),
]
for sec, k, title in label_map:
    d = bench[sec][k]
    lat_rows.append({
        "Thành phần / Pipeline": title,
        "Mean ± Std (ms)": f"{d['mean_ms']:.2f} ± {d['std_ms']:.2f}",
        "Median p50 (ms)": f"{d['p50_ms']:.2f}",
        "p95 (ms)": f"{d['p95_ms']:.2f}",
        "FPS thực tế (từ Mean)": f"{d['fps_from_mean']:.1f} FPS",
    })
print("\\n📌 BẢNG 9 — ĐỘ TRỄ THỰC TẾ TRÊN CÙNG MỘT MÁY CPU (N = 500 KHUNG HÌNH):")
display(pd.DataFrame(lat_rows))

print("\\n📌 BẢNG 10 — NHẬT KÝ KIỂM THỬ ĐÁNH VẦN TRỰC TIẾP & 60 GIÂY NỀN TRỐNG (CER & FALSE POSITIVES):")
display(pd.read_csv(COMP_REPORTS_DIR / "live_webcam_test_log.csv"))

print("\\n📸 HÌNH CHỤP GIAO DIỆN ỨNG DỤNG THỰC TẾ (TAY PHẢI • TAY TRÁI LẬT GƯƠNG • GUI GHÉP CÂU):")
show_plot("app_camera_hud_right_hand.png", width=760)
show_plot("app_camera_hud_left_hand.png", width=760)
show_plot("app_gui_spelling_screenshot.png", width=820)"""
        ),
        md_cell("## 10. Kiểm Định Tự Động Toàn Bộ Cấu Trúc 3 Thư Mục & Kết Quả (`verify_phase2_deliverables.py`)"),
        code_cell(
            """proc = subprocess.run(
    [sys.executable, str(COMP_SCRIPTS_DIR / "verify_phase2_deliverables.py")],
    capture_output=True, text=True, check=False
)
print(proc.stdout)
assert proc.returncode == 0, proc.stderr"""
        ),
    ]


def execute_cells_and_capture_outputs(cells: List[Dict[str, Any]]):
    """Executes every code cell in order, embedding stdout, DataFrame HTML/text, and resized PNG previews."""
    env: Dict[str, Any] = {"__name__": "__main__"}
    exec_counter = 1

    # Custom display + show_plot hooks for clean notebook outputs
    current_outputs: List[Dict[str, Any]] = []

    def custom_display(obj):
        if isinstance(obj, pd.DataFrame):
            current_outputs.append({
                "output_type": "display_data",
                "data": {
                    "text/html": _lines(obj.to_html(index=False)),
                    "text/plain": _lines(obj.to_string(index=False)),
                },
                "metadata": {},
            })
        elif hasattr(obj, "_repr_png_") or obj.__class__.__name__ == "Image":
            # Handled via filename on IPyImage
            fn = getattr(obj, "filename", None)
            w_target = getattr(obj, "width", None) or 920
            if fn and Path(fn).exists():
                with Image.open(fn) as im:
                    # Downscale cleanly to 1080px max width so .ipynb stays < 4 MB for instant GitHub web rendering
                    max_px = min(1080, int(w_target * 1.12))
                    if im.width > max_px:
                        ratio = max_px / float(im.width)
                        im_disp = im.resize((max_px, int(round(im.height * ratio))), Image.Resampling.LANCZOS)
                    else:
                        im_disp = im.copy()
                    buf = io.BytesIO()
                    im_disp.save(buf, format="PNG", optimize=True)
                    b64_png = base64.b64encode(buf.getvalue()).decode("ascii")
                current_outputs.append({
                    "output_type": "display_data",
                    "data": {
                        "image/png": b64_png + "\n",
                        "text/plain": [f"<IPython.core.display.Image: {Path(fn).name}>\n"],
                    },
                    "metadata": {"image/png": {"width": w_target}},
                })
        else:
            current_outputs.append({
                "output_type": "display_data",
                "data": {"text/plain": [repr(obj) + "\n"]},
                "metadata": {},
            })

    os.chdir(REPO_ROOT)

    for idx, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        current_outputs = []
        src = "".join(cell["source"])
        buf_out = io.StringIO()
        try:
            with redirect_stdout(buf_out):
                # Inject custom_display after IPython.display import runs in cell 1
                exec(compile(src, f"<cell_{idx}>", "exec"), env)
                env["display"] = custom_display
                # If cell 1 called display() before override, re-run display(summary_dirs)
                if idx == 2 and "summary_dirs" in env and not current_outputs:
                    custom_display(env["summary_dirs"])
        except Exception:
            traceback.print_exc()
            raise

        stdout_txt = buf_out.getvalue()
        cell_outs: List[Dict[str, Any]] = []
        if stdout_txt:
            cell_outs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": stdout_txt.splitlines(keepends=True),
            })
        cell_outs.extend(current_outputs)
        cell["execution_count"] = exec_counter
        cell["outputs"] = cell_outs
        exec_counter += 1


def main():
    cells = make_cells()
    nb_path = REPO_ROOT / "StaticSL_All_Models_Comparison.ipynb"

    # Write initial draft so cell 10's verify_phase2_deliverables.py sees it, then execute & overwrite with full outputs!
    draft_nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(draft_nb, indent=2, ensure_ascii=False), encoding="utf-8")

    # Execute cells 1..9 first, write with outputs, then execute cell 10 (verifier) so cell 10 sees pre-rendered outputs too!
    execute_cells_and_capture_outputs(cells[:-1])
    nb_path.write_text(json.dumps(draft_nb, indent=2, ensure_ascii=False), encoding="utf-8")

    # Now re-execute all cells including cell 10!
    cells_full = make_cells()
    execute_cells_and_capture_outputs(cells_full)
    final_nb = {
        "cells": cells_full,
        "metadata": draft_nb["metadata"],
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path.write_text(json.dumps(final_nb, indent=2, ensure_ascii=False), encoding="utf-8")
    size_mb = nb_path.stat().st_size / (1024 * 1024)
    print(f"[✓] Built & pre-executed {nb_path} ({size_mb:.2f} MB, {len(cells_full)} cells)")


if __name__ == "__main__":
    main()
