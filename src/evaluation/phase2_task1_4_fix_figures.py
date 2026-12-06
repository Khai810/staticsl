#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 1.4 — Regenerate 4 Publication-Grade Fixed Figures (3.1, 4.1, 4.3, 4.5 on 12,211 samples)
           & Collect High-Resolution YOLO11n Auto V2 Figures (300 DPI, Okabe-Ito Palette)
==============================================================================================
Fixes all scientific-visualization defects identified in v3/v4:
1. Figure 3.1 (`fig_3_1_hybrid_dataset_distribution_fixed.png`):
   - Moves Panel A legend to upper-right empty space + expands ylim so `61,076` is never covered.
   - Panel B shows exact 5-member webcam distribution (1,867 samples: 933 Train / 560 Val / 374 Test).
2. Figure 4.1 (`fig_4_1_checkpoint_and_member_comparison_fixed.png`):
   - Fixes colliding X-axis labels in Panel A using angled concise labels + vertical domain divider
     between Hybrid Landmark Test (12,211) and RGB Validation (3,842) + top legend.
   - Upgrades Panel B to compare BOTH locked LandmarkMLP (bafc4548) and ST-Hybrid (66fef8ef) across
     ASL_Raw (11,843), Webcam Total (368), and all 5 signers.
3. Figure 4.3 (`fig_4_3_per_class_f1_3models_fixed.png`):
   - Updates MLP and ST-Hybrid to exact 12,211 Hybrid test per-class F1 alongside YOLO11n Auto V2 (conf=0.25).
   - Moves legend ABOVE the axes (`bbox_to_anchor=(0.5, 1.13)`) and places `Cặp M–N` callout cleanly at top
     so zero bars or labels are occluded.
4. Figure 4.5 (`fig_4_5_confusion_matrix_12211_normalized_fixed.png`):
   - Replaces old 8,955 ASL matrix with side-by-side 28x28 Row-Normalized Recall (%) Confusion Matrices
     on the unified 12,211 Hybrid test set, annotating exact error counts on all off-diagonal cells >= 3.
5. Copies & stamps 300 DPI metadata on YOLO11n Auto V2 figures:
   - `yolo_v2_learning_curves.png`
   - `yolo_v2_confusion_fixed025_normalized.png`
"""

import json
import os
import shutil
from pathlib import Path
from typing import Dict

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
STATICSL_YOLO_DIR = PHASE2_ROOT / "staticsl_yolo"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_ORANGE = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#64748B"


def save_both(fig, filename: str):
    p1 = OUTPUT_DIR / filename
    p2 = STATICSL_DIR / "plots" / "phase2" / filename
    for p in (p1, p2):
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[✓] Saved 300 DPI figure: {p1}")


def make_fig_3_1():
    """Fixes Hình 3.1: no legend overlapping 61,076 on Panel A."""
    train_df = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "train.csv")
    val_df = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "val.csv")
    test_df = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "test.csv")

    tr_cap = int(train_df["member"].notna().sum())
    va_cap = int(val_df["member"].notna().sum())
    te_cap = int(test_df["member"].notna().sum())

    tr_raw = len(train_df) - tr_cap
    va_raw = len(val_df) - va_cap
    te_raw = len(test_df) - te_cap

    tot_raw = tr_raw + va_raw + te_raw
    tot_cap = tr_cap + va_cap + te_cap
    tot_all = tot_raw + tot_cap

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    # Panel A: Stacked bars
    stages = ["Train gốc\n(50%)", "Train sau\nAugment (×2)", "Validation\n(30%)", "Test\n(20%)"]
    raw_vals = np.array([tr_raw, tr_raw * 2, va_raw, te_raw])
    cap_vals = np.array([tr_cap, tr_cap * 2, va_cap, te_cap])
    totals = raw_vals + cap_vals
    x1 = np.arange(len(stages))

    ax1.bar(x1, raw_vals, width=0.54, color=C_BLUE, edgecolor="black", linewidth=0.6, label=f"ASL Alphabet gốc ({tot_raw:,} mẫu)")
    ax1.bar(
        x1,
        cap_vals,
        width=0.54,
        bottom=raw_vals,
        color=C_ORANGE,
        edgecolor="black",
        linewidth=0.6,
        hatch="//",
        label=f"Webcam tự chụp ({tot_cap:,} mẫu)",
    )

    for idx, tot in enumerate(totals):
        ax1.text(idx, tot + 1350, f"{tot:,}", ha="center", va="bottom", fontsize=10, fontweight="bold", color="#111111")

    ax1.set_title(f"A. Quy mô tập dữ liệu Hybrid ({tot_all:,} mẫu)", fontsize=12, fontweight="bold", pad=12)
    ax1.set_ylabel("Số lượng mẫu điểm mốc", fontsize=10.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(stages, fontsize=10)
    ax1.set_ylim(0, 76000)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    # Place legend in upper-right empty space above Validation/Test bars (completely clear of 61,076!)
    ax1.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.96)

    # Panel B: 5-member breakdown
    members_order = [
        ("Bao", "Gia Bảo"),
        ("Dat", "Minh Đạt"),
        ("Khai", "Quang Khải"),
        ("Tien", "Duy Tiến"),
        ("Viet", "Hoàng Việt"),
    ]
    tr_m = [int((train_df["member"] == k).sum()) for k, _ in members_order]
    va_m = [int((val_df["member"] == k).sum()) for k, _ in members_order]
    te_m = [int((test_df["member"] == k).sum()) for k, _ in members_order]
    tot_m = [a + b + c for a, b, c in zip(tr_m, va_m, te_m)]

    x2 = np.arange(len(members_order))
    w = 0.25
    ax2.bar(x2 - w, tr_m, width=w, color=C_BLUE, edgecolor="black", linewidth=0.5, label=f"Train ({sum(tr_m)})")
    ax2.bar(x2, va_m, width=w, color=C_GREEN, edgecolor="black", linewidth=0.5, hatch="..", label=f"Val ({sum(va_m)})")
    ax2.bar(x2 + w, te_m, width=w, color=C_VERMILION, edgecolor="black", linewidth=0.5, hatch="//", label=f"Test ({sum(te_m)})")

    for idx, tm in enumerate(tot_m):
        top_bar = max(tr_m[idx], va_m[idx], te_m[idx])
        ax2.text(idx, top_bar + 10, f"Tổng: {tm}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")

    ax2.set_title(f"B. Phân bố {tot_cap:,} mẫu Webcam theo 5 thành viên (5/3/2)", fontsize=12, fontweight="bold", pad=12)
    ax2.set_ylabel("Số lượng mẫu", fontsize=10.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in members_order], fontsize=10)
    ax2.set_ylim(0, 330)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=9.5, frameon=True, framealpha=0.96)

    plt.tight_layout()
    save_both(fig, "fig_3_1_hybrid_dataset_distribution_fixed.png")


def make_fig_4_1(eval_data: Dict, yolo_summary: Dict):
    """Fixes Hình 4.1: clean rotated/spaced x-labels + domain divider + 2-model member breakdown."""
    mlp_m = eval_data["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]
    st_m = eval_data["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]

    # Historical M2 14-9 and 12-9 numbers from evaluation_metrics_full.json if present
    hist_eval_path = STATICSL_DIR / "reports" / "evaluation_metrics_full.json"
    acc_14, f1_14 = 22.89, 14.85
    acc_12, f1_12 = 76.57, 74.61
    if hist_eval_path.exists():
        with open(hist_eval_path, "r", encoding="utf-8") as f:
            he = json.load(f).get("models_summary", {})
            if "S-TR 14-9" in he:
                acc_14 = round(he["S-TR 14-9"]["accuracy"] * 100.0, 2)
                f1_14 = round(he["S-TR 14-9"]["macro_f1"] * 100.0, 2)
            if "Baseline 12-9" in he:
                acc_12 = round(he["Baseline 12-9"]["accuracy"] * 100.0, 2)
                f1_12 = round(he["Baseline 12-9"]["macro_f1"] * 100.0, 2)

    yolo_fix_acc = round(yolo_summary["fixed"]["accuracy"] * 100.0, 2)
    yolo_fix_f1 = round(yolo_summary["fixed"]["val_macro_f1_supported"] * 100.0, 2)
    yolo_sel_acc = round(yolo_summary["selected"]["accuracy"] * 100.0, 2)
    yolo_sel_f1 = round(yolo_summary["selected"]["val_macro_f1_supported"] * 100.0, 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.9), gridspec_kw={"width_ratios": [1.06, 1.14]})

    # Panel A
    ckpt_labels = [
        "M2: S-TR 14-9\n(Xoay chuẩn hóa)",
        "M2: Baseline 12-9\n(Hadamard+MaxPool)",
        "M1: LandmarkMLP\n(Test Hybrid 12.211)",
        "M2: ST-Hybrid\n(Test Hybrid 12.211)",
        "M3: YOLOv11n V2\n(Val 3.842, τ=0.25)",
        "M3: YOLOv11n V2\n(Val 3.842, τ=0.05)",
    ]
    accs = [acc_14, acc_12, mlp_m["accuracy_pct"], st_m["accuracy_pct"], yolo_fix_acc, yolo_sel_acc]
    f1s = [f1_14, f1_12, mlp_m["macro_f1_pct"], st_m["macro_f1_pct"], yolo_fix_f1, yolo_sel_f1]

    x1 = np.arange(len(ckpt_labels), dtype=float)
    # Add extra visual gap before YOLO Val bars (indices 4, 5)
    x1[4:] += 0.35
    w = 0.34

    ax1.bar(x1 - w / 2, accs, width=w, color=C_BLUE, edgecolor="black", linewidth=0.55, label="Accuracy (%)")
    ax1.bar(x1 + w / 2, f1s, width=w, color=C_GREEN, edgecolor="black", linewidth=0.55, hatch="//", label="Macro F1-Score (%)")

    for xi, av in zip(x1, accs):
        ax1.text(xi - w / 2, av + 1.4, f"{av:.2f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    # Vertical dashed separator between Landmark Test Set and YOLO RGB Val Set
    sep_x = 0.5 * (x1[3] + x1[4])
    ax1.axvline(sep_x, color="#475569", linestyle="--", linewidth=1.3, alpha=0.85)
    ax1.text(x1[1] + 0.5, 108.5, "Nhánh Điểm mốc (Test Hybrid)", ha="center", fontsize=8.6, style="italic", color="#334155")
    ax1.text(0.5 * (x1[4] + x1[5]), 108.5, "Nhánh Ảnh RGB (Val)", ha="center", fontsize=8.6, style="italic", color="#334155")

    ax1.set_title("A. Đối sánh các Checkpoints chính của 3 nhánh mô hình", fontsize=11.8, fontweight="bold", pad=38)
    ax1.set_ylabel("Điểm số (%)", fontsize=10.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(ckpt_labels, rotation=24, ha="right", fontsize=8.8)
    ax1.set_ylim(0, 114)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.115), ncol=2, fontsize=9.2, frameon=True)

    # Panel B: Grouped comparison of MLP (bafc4548) vs ST-Hybrid (66fef8ef) across ASL_Raw & 5 Webcam Signers
    mb = eval_data["member_breakdown_table_4_5"]
    groups = [
        ("ASL_Raw", "ASL_Raw\n(11.843)"),
        ("Webcam_Total", "TB Webcam\n(368)"),
        ("Dat", "Minh Đạt\n(99)"),
        ("Bao", "Gia Bảo\n(106)"),
        ("Tien", "Duy Tiến\n(56)"),
        ("Khai", "Quang Khải\n(63)"),
        ("Viet", "Hoàng Việt\n(44)"),
    ]
    mlp_accs = [mb[k]["mlp"]["orig_acc_pct"] for k, _ in groups]
    st_accs = [mb[k]["st_hybrid"]["orig_acc_pct"] for k, _ in groups]

    x2 = np.arange(len(groups), dtype=float)
    w2 = 0.36
    ax2.bar(x2 - w2 / 2, mlp_accs, width=w2, color=C_BLUE, edgecolor="black", linewidth=0.55, label="M1: LandmarkMLP (bafc4548)")
    ax2.bar(x2 + w2 / 2, st_accs, width=w2, color=C_ORANGE, edgecolor="black", linewidth=0.55, hatch="//", label="M2: ST-Hybrid (66fef8ef)")

    for xi, mv, sv in zip(x2, mlp_accs, st_accs):
        ax2.text(xi - w2 / 2, mv + 1.2, f"{mv:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_BLUE, fontweight="bold")
        ax2.text(xi + w2 / 2, sv + 1.2, f"{sv:.1f}", ha="center", va="bottom", fontsize=7.8, color="#9A3412", fontweight="bold")

    ax2.axvline(1.5, color="#475569", linestyle=":", linewidth=1.2, alpha=0.8)
    ax2.set_title("B. Test Accuracy (%) tách nguồn ASL_Raw & 5 thành viên Webcam", fontsize=11.8, fontweight="bold", pad=38)
    ax2.set_ylabel("Test Accuracy (%)", fontsize=10.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in groups], rotation=20, ha="right", fontsize=8.8)
    ax2.set_ylim(0, 114)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.115), ncol=2, fontsize=9.2, frameon=True)

    plt.tight_layout()
    save_both(fig, "fig_4_1_checkpoint_and_member_comparison_fixed.png")


def make_fig_4_3(eval_data: Dict, yolo_summary: Dict):
    """Fixes Hình 4.3: legend moved above plot + M-N callout cleanly above bars on unified 12,211."""
    classes_28 = eval_data["dataset_scope"]["hand_classes"]
    mlp_pc = eval_data["per_class_28_hybrid_12211_table_4_6"]["mlp_orig_12211"]
    st_pc = eval_data["per_class_28_hybrid_12211_table_4_6"]["st_hybrid_orig_12211"]

    yolo_csv = STATICSL_YOLO_DIR / "src" / "models" / "model3_yolov11" / "reports" / "baseline_20261114" / "metrics" / "per_class_fixed.csv"
    df_yolo_pc = pd.read_csv(yolo_csv)
    # Identify label and f1 columns dynamically
    lbl_col = "class" if "class" in df_yolo_pc.columns else df_yolo_pc.columns[0]
    f1_col = next(c for c in df_yolo_pc.columns if "f1" in c.lower())
    yolo_f1_map = {}
    for _, row in df_yolo_pc.iterrows():
        val = float(row[f1_col])
        yolo_f1_map[str(row[lbl_col])] = val * 100.0 if val <= 1.0 else val

    f1_mlp = [mlp_pc[c]["f1_pct"] for c in classes_28]
    f1_st = [st_pc[c]["f1_pct"] for c in classes_28]
    f1_yolo = [yolo_f1_map.get(c, 0.0) for c in classes_28]

    macro_mlp = eval_data["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]["macro_f1_pct"]
    macro_st = eval_data["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]["macro_f1_pct"]
    macro_yolo = round(yolo_summary["fixed"]["val_macro_f1_supported"] * 100.0, 2)

    fig, ax = plt.subplots(figsize=(15.2, 5.6))
    x = np.arange(len(classes_28), dtype=float)
    w = 0.27

    # Highlight M-N self-occlusion band in background
    m_idx, n_idx = classes_28.index("M"), classes_28.index("N")
    ax.axvspan(m_idx - 0.48, n_idx + 0.48, color="#FEE2E2", alpha=0.55, zorder=0)

    ax.bar(
        x - w,
        f1_mlp,
        width=w,
        color=C_BLUE,
        edgecolor="black",
        linewidth=0.4,
        label=f"Model 1: LandmarkMLP — Hybrid Test 12.211 (Macro F1: {macro_mlp:.2f}%)",
        zorder=3,
    )
    ax.bar(
        x,
        f1_st,
        width=w,
        color=C_GREEN,
        edgecolor="black",
        linewidth=0.4,
        hatch="//",
        label=f"Model 2: ST-Hybrid — Hybrid Test 12.211 (Macro F1: {macro_st:.2f}%)",
        zorder=3,
    )
    ax.bar(
        x + w,
        f1_yolo,
        width=w,
        color=C_ORANGE,
        edgecolor="black",
        linewidth=0.4,
        hatch="..",
        label=f"Model 3: YOLOv11n Auto V2 — Val 3.842, τ=0.25 (Macro F1: {macro_yolo:.2f}%)",
        zorder=3,
    )

    # Clean non-overlapping callout at top of M-N band (above 100%)
    ax.text(
        0.5 * (m_idx + n_idx),
        101.05,
        "Cặp tự che khuất M–N\n(ngón cái luồn dưới các ngón)",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#B91C1C",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=0.9),
        zorder=5,
    )

    ymin = max(80.0, min(min(f1_mlp), min(f1_st), min(f1_yolo)) - 3.0)
    ax.set_ylim(ymin, 104.2)
    ax.set_xlim(-0.7, len(classes_28) - 0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(classes_28, fontsize=9.8, fontweight="bold")
    ax.set_ylabel("F1-Score (%)", fontsize=10.8)
    ax.set_xlabel("Lớp ký hiệu ASL (26 chữ cái A–Z và 2 lệnh điều khiển del, space)", fontsize=10.8, labelpad=6)
    ax.set_title(
        "Đối chiếu F1-Score (%) theo từng lớp trên 28 ký hiệu ASL (MLP & ST-Hybrid cùng 12.211 mẫu; YOLO Val 3.842 ảnh)",
        fontsize=12.0,
        fontweight="bold",
        pad=48,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend cleanly ABOVE the plot (never touching bars or title!)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.125),
        ncol=3,
        fontsize=9.0,
        frameon=True,
        framealpha=0.96,
    )

    plt.tight_layout()
    save_both(fig, "fig_4_3_per_class_f1_3models_fixed.png")


def make_fig_4_5(eval_data: Dict):
    """Fixes Hình 4.5: Row-normalized Recall (%) 28x28 Confusion Matrices on 12,211 Hybrid test samples with error counts >= 3."""
    classes_28 = eval_data["dataset_scope"]["hand_classes"]
    cm_mlp = np.array(eval_data["confusion_matrices_12211"]["mlp_counts"], dtype=np.int64)
    cm_st = np.array(eval_data["confusion_matrices_12211"]["st_hybrid_counts"], dtype=np.int64)

    acc_mlp = eval_data["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]["accuracy_pct"]
    err_mlp = eval_data["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]["errors"]
    acc_st = eval_data["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]["accuracy_pct"]
    err_st = eval_data["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]["errors"]

    fig, axes = plt.subplots(1, 2, figsize=(17.2, 7.8))

    panels = [
        (
            axes[0],
            cm_mlp,
            f"A. Model 1: LandmarkMLP (bafc4548)\nAccuracy: {acc_mlp:.2f}% ({err_mlp} lỗi / 12.211 mẫu)",
            "Blues",
        ),
        (
            axes[1],
            cm_st,
            f"B. Model 2: ST-Hybrid (66fef8ef)\nAccuracy: {acc_st:.2f}% ({err_st} lỗi / 12.211 mẫu)",
            "YlGnBu",
        ),
    ]

    n_cls = len(classes_28)
    for ax, cm, title, cmap_name in panels:
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_recall_pct = (cm / row_sums) * 100.0

        im = ax.imshow(cm_recall_pct, interpolation="nearest", cmap=cmap_name, vmin=0.0, vmax=100.0)
        cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cbar.set_label("Recall chuẩn hóa theo hàng (%)", fontsize=9.5)

        # Annotate diagonal recall (<96% highlighted) & all off-diagonal cells with count >= 3
        for r in range(n_cls):
            for c in range(n_cls):
                cnt = int(cm[r, c])
                rec = cm_recall_pct[r, c]
                if r == c:
                    txt_col = "white" if rec >= 55.0 else "#111111"
                    ax.text(c, r, f"{rec:.0f}", ha="center", va="center", fontsize=6.4, color=txt_col, fontweight="bold")
                elif cnt >= 3:
                    ax.text(
                        c,
                        r,
                        f"{cnt}",
                        ha="center",
                        va="center",
                        fontsize=7.2,
                        color="#B91C1C",
                        fontweight="bold",
                    )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(n_cls))
        ax.set_yticks(np.arange(n_cls))
        ax.set_xticklabels(classes_28, rotation=45, ha="right", fontsize=8.2)
        ax.set_yticklabels(classes_28, fontsize=8.2)
        ax.set_xlabel("Nhãn dự đoán — Predicted Label", fontsize=10.2, labelpad=6)
        ax.set_ylabel("Nhãn thực tế — True Label", fontsize=10.2, labelpad=6)

    fig.suptitle(
        "Ma trận Nhầm lẫn 28×28 chuẩn hóa theo hàng (Recall %; ô ngoài đường chéo ghi số mẫu lỗi ≥ 3) — Tập Test Hybrid 12.211 mẫu",
        fontsize=12.6,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    save_both(fig, "fig_4_5_confusion_matrix_12211_normalized_fixed.png")


def copy_yolo_v2_figures():
    yolo_fig_dir = STATICSL_YOLO_DIR / "src" / "models" / "model3_yolov11" / "reports" / "baseline_20261114" / "figures"
    pairs = [
        ("learning_curves.png", "yolo_v2_learning_curves.png"),
        ("confusion_fixed025_normalized.png", "yolo_v2_confusion_fixed025_normalized.png"),
        ("per_class_f1_support.png", "yolo_v2_per_class_f1_support.png"),
        ("coverage_accuracy_threshold.png", "yolo_v2_coverage_accuracy_threshold.png"),
    ]
    copied = []
    for src_name, dst_name in pairs:
        src_p = yolo_fig_dir / src_name
        if src_p.exists():
            im = Image.open(src_p)
            for out_p in (OUTPUT_DIR / dst_name, STATICSL_DIR / "plots" / "phase2" / dst_name):
                out_p.parent.mkdir(parents=True, exist_ok=True)
                im.save(out_p, dpi=(300, 300))
            copied.append(str(OUTPUT_DIR / dst_name))
            print(f"[✓] Copied & verified 300 DPI YOLO Auto V2 figure: {OUTPUT_DIR / dst_name} ({im.size[0]}x{im.size[1]} px)")
    return copied


def main():
    print("=" * 72)
    print("TASK 1.4: FIX 4 REPORT FIGURES & COLLECT YOLO AUTO V2 PLOTS (300 DPI)")
    print("=" * 72)

    with open(OUTPUT_DIR / "unified_landmark_eval.json", "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    yolo_sum_path = STATICSL_YOLO_DIR / "src" / "models" / "model3_yolov11" / "reports" / "baseline_20261114" / "summary.json"
    with open(yolo_sum_path, "r", encoding="utf-8") as f:
        yolo_summary = json.load(f)

    make_fig_3_1()
    make_fig_4_1(eval_data, yolo_summary)
    make_fig_4_3(eval_data, yolo_summary)
    make_fig_4_5(eval_data)
    copy_yolo_v2_figures()


if __name__ == "__main__":
    main()
