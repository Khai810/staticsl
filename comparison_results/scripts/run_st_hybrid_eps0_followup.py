#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Post-hoc Follow-up Pipeline: Re-train & Evaluate ST-Hybrid with Label Smoothing ε = 0.0
=======================================================================================
Implements Steps 1 -> 5a of "Hướng dẫn chạy lại ST-Hybrid với ε = 0.pdf" WITHOUT touching
or overwriting any locked Phase-2 artifacts (`66fef8ef`, `bafc4548`, `78ae423a`):

- Step 1: Train new TensorFlow/Keras 3 ST-Hybrid checkpoint with `label_smoothing = 0.0`
          on the exact canonical 5/3/2 Hybrid split (30,538 / 18,323 / 12,217),
          `seed = 42`, `epochs = 18` (configurable via `--epochs`), `batch_size = 64`,
          `AdamW` (`wd = 1e-4`), `CosineDecay` (`1e-3`, `alpha = 0.01`),
          `Light Skeleton Aug + Mirror 50%`, selecting best `val_accuracy`.
          Saved to: `STHybrid/checkpoints/model_optimized_st_hybrid_eps0.keras`.
- Step 2: Compute and lock full SHA256 hash of the new checkpoint (verifying original
          `66fef8ef` and `bafc4548` remain 100% untouched).
- Step 3: Run E1 on the exact 12,211 hand test samples (plus 24,422 two-hand & 12,217 full)
          and compute BOTH paired 2x2 McNemar tests:
            (a) ST-Hybrid (ε = 0, new) vs LandmarkMLP (`bafc4548`)
            (b) ST-Hybrid (ε = 0, new) vs ST-Hybrid (`ε = 0.05`, `66fef8ef`)
- Step 4: Run E6 selective prediction & calibration on the exact 12,211 samples:
          `AURC`, `ECE (15 bins)`, `MCE`, `Brier Score`, `NLL`, `Cov@0.95`,
          and Equal-Coverage table across `[100%, 98%, 96%, 95%, 90%, 85%, 80%]`,
          plus 3-way 300-DPI plots (`fig_risk_coverage_3way_eps0.png`,
          `fig_reliability_diagram_3way_eps0.png`).
- Step 5a: Run E4 fast webcam evaluation on the `368` in-distribution webcam test samples
           (overall + 5 team members breakdown), documenting that 5-fold LOSO retraining
           is omitted per the PDF time-budget note.
- Reporting: Exports JSON, aligned per-sample CSV, and a ready-to-paste Markdown report
             containing the required 3-row side-by-side table and post-hoc disclosure.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["PYTHONHASHSEED"] = "42"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar

from repo_paths import (
    COMP_PLOTS_DIR,
    COMP_REPORTS_DIR,
    DATA_DIR,
    MLP_DIR,
    REPO_ROOT,
    STHYBRID_DIR,
)

# Reuse exact architecture, dataset, normalization, and metric functions from locked codebase
from configs.config import PreprocessConfig
from src.datasets.dataset import FlexibleLandmarkDataset
from src.models.st_hybrid import build_optimized_st_hybrid_model, load_st_hybrid_compat
from src.preprocessing.normalization import normalize_12_9

from phase2_task1_1_unified_eval import (
    ASL_CLASSES_29,
    FEATURE_COLS,
    HAND_CLASSES_28,
    compute_per_class_table,
    compute_summary_metrics,
    load_mlp_checkpoint,
    mirror_flat_63,
    normalize_mlp_max_abs,
    predict_mlp_probs,
    sha256_file,
    top_confused_pairs,
    wilson_ci_95,
)
from phase2_task1_2_risk_coverage_ece import (
    compute_aurc_exact,
    compute_brier_and_nll,
    compute_ece_and_bins,
    evaluate_at_equal_coverages,
    evaluate_at_fixed_thresholds,
)

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

# Okabe-Ito colorblind-safe 3-model palette
COLOR_MLP = "#0072B2"      # Blue: LandmarkMLP (bafc4548)
COLOR_ST_005 = "#009E73"   # Teal: ST-Hybrid original (ε = 0.05, 66fef8ef)
COLOR_ST_000 = "#D55E00"   # Vermilion: ST-Hybrid new (ε = 0.0)
COLOR_DIAG = "#555555"
COLOR_GAP = "#E69F00"


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def verify_locked_artifacts_untouched(
    mlp_ckpt_path: Path,
    st_orig_ckpt_path: Path,
    train_csv: Path,
    val_csv: Path,
    test_csv: Path,
) -> Dict[str, str]:
    assert mlp_ckpt_path.exists(), f"Missing MLP checkpoint: {mlp_ckpt_path}"
    assert st_orig_ckpt_path.exists(), f"Missing original ST-Hybrid checkpoint: {st_orig_ckpt_path}"
    assert train_csv.exists() and val_csv.exists() and test_csv.exists(), "Missing Hybrid 5/3/2 CSV manifests"

    mlp_sha = sha256_file(mlp_ckpt_path)
    st_orig_sha = sha256_file(st_orig_ckpt_path)
    test_sha = sha256_file(test_csv)

    assert mlp_sha.startswith("bafc4548"), f"Locked MLP SHA256 mismatch: {mlp_sha}"
    assert st_orig_sha.startswith("66fef8ef"), f"Original ST-Hybrid SHA256 mismatch: {st_orig_sha}"
    assert test_sha.startswith("78ae423a"), f"Canonical test.csv SHA256 mismatch: {test_sha}"

    n_train = sum(1 for _ in open(train_csv, "r", encoding="utf-8")) - 1
    n_val = sum(1 for _ in open(val_csv, "r", encoding="utf-8")) - 1
    n_test = sum(1 for _ in open(test_csv, "r", encoding="utf-8")) - 1
    assert (n_train, n_val, n_test) == (30538, 18323, 12217), (
        f"Unexpected split sizes: train={n_train}, val={n_val}, test={n_test}"
    )

    return {
        "mlp_sha256": mlp_sha,
        "st_orig_sha256": st_orig_sha,
        "train_sha256": sha256_file(train_csv),
        "val_sha256": sha256_file(val_csv),
        "test_sha256": test_sha,
    }


def compute_paired_mcnemar(
    corr_ref: np.ndarray,
    corr_cand: np.ndarray,
    ref_name: str,
    cand_name: str,
) -> Dict:
    """
    Paired 2x2 McNemar test comparing `cand_name` against `ref_name`:
      n_11: both correct
      n_10: ref correct, cand wrong
      n_01: ref wrong, cand correct
      n_00: both wrong
    """
    c_ref = corr_ref.astype(bool)
    c_cand = corr_cand.astype(bool)
    n_total = int(len(c_ref))
    n_11 = int(np.sum(c_ref & c_cand))
    n_10 = int(np.sum(c_ref & ~c_cand))
    n_01 = int(np.sum(~c_ref & c_cand))
    n_00 = int(np.sum(~c_ref & ~c_cand))
    assert n_11 + n_10 + n_01 + n_00 == n_total

    table_2x2 = [[n_11, n_10], [n_01, n_00]]
    if (n_10 + n_01) > 0:
        res_chi2 = mcnemar(table_2x2, exact=False, correction=True)
        res_exact = mcnemar(table_2x2, exact=True)
        chi2_val = float(res_chi2.statistic)
        p_cc = float(res_chi2.pvalue)
        p_ex = float(res_exact.pvalue)
    else:
        chi2_val, p_cc, p_ex = 0.0, 1.0, 1.0

    return {
        "reference_model": ref_name,
        "candidate_model": cand_name,
        "n_samples": n_total,
        "table_2x2": table_2x2,
        "n_11_both_correct": n_11,
        "n_10_ref_only_correct": n_10,
        "n_01_cand_only_correct": n_01,
        "n_00_both_wrong": n_00,
        "discordant_pairs": n_10 + n_01,
        "net_correct_diff_cand_minus_ref": n_01 - n_10,
        "chi2_continuity_corrected": chi2_val,
        "p_value_continuity_corrected": p_cc,
        "p_value_exact_binomial": p_ex,
        "significant_at_alpha_0_05": bool(p_cc < 0.05),
    }


def train_st_hybrid_eps0(
    ckpt_out_path: Path,
    hist_out_path: Path,
    epochs: int = 18,
    batch_size: int = 64,
    seed: int = 42,
) -> Dict:
    """
    Step 1: Exact mirror of `STHybrid/src/training/train_optimized.py`, changing ONLY:
      - `label_smoothing=0.0` (instead of `0.05`)
      - output paths (`ckpt_out_path` and `hist_out_path`) so `66fef8ef` is untouched.
    """
    cfg = PreprocessConfig()
    assert os.path.abspath(str(ckpt_out_path)) != os.path.abspath(cfg.ckpt_optimized), (
        "SAFETY ABORT: Output checkpoint path must NEVER equal locked model_optimized_st_hybrid.keras!"
    )

    orig_ref = load_st_hybrid_compat(cfg.ckpt_optimized, num_classes=cfg.num_classes)
    orig_params = int(orig_ref.count_params())
    del orig_ref

    set_all_seeds(seed)

    print("=" * 76)
    print("STEP 1: TRAIN NEW ST-HYBRID CHECKPOINT WITH LABEL SMOOTHING ε = 0.0 (KERAS 3)")
    print("=" * 76)
    print(f"  Train manifest : {cfg.train_manifest}")
    print(f"  Val manifest   : {cfg.val_manifest}")
    print(f"  Output ckpt    : {ckpt_out_path}")
    print(f"  Config         : epochs={epochs}, batch_size={batch_size}, seed={seed}, label_smoothing=0.0")

    train_ds = FlexibleLandmarkDataset(
        csv_path=cfg.train_manifest,
        class_labels=cfg.class_labels,
        batch_size=batch_size,
        norm_mode="12_9",
        augment=True,
        shuffle=True,
        seed=seed,
    )
    val_ds = FlexibleLandmarkDataset(
        csv_path=cfg.val_manifest,
        class_labels=cfg.class_labels,
        batch_size=batch_size,
        norm_mode="12_9",
        augment=False,
        shuffle=False,
    )

    model = build_optimized_st_hybrid_model(
        num_classes=cfg.num_classes,
        embed_dim=cfg.embed_dim,
        num_heads=cfg.num_heads,
        mlp_dim=cfg.mlp_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    )

    total_steps = len(train_ds) * epochs
    lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=cfg.learning_rate,
        decay_steps=total_steps,
        alpha=0.01,
    )
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr_schedule,
        weight_decay=cfg.weight_decay,
    )

    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.0),
        metrics=["accuracy"],
    )

    n_params = int(model.count_params())
    assert n_params == orig_params, (
        f"Parameter count mismatch vs original 66fef8ef ({orig_params}): got {n_params}"
    )

    ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
    hist_out_path.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_out_path.exists():
        ckpt_out_path.unlink()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_out_path),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            mode="max",
            verbose=1,
        ),
    ]

    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    elapsed_sec = time.perf_counter() - t0

    val_accs = [float(v) for v in history.history["val_accuracy"]]
    best_epoch_1idx = int(np.argmax(val_accs)) + 1
    best_val_acc = float(np.max(val_accs))

    history_payload = {
        "config": {
            "framework": f"TensorFlow {tf.__version__} / Keras {tf.keras.__version__}",
            "epochs_configured": epochs,
            "epochs_ran": len(val_accs),
            "best_epoch": best_epoch_1idx,
            "best_val_accuracy": best_val_acc,
            "batch_size": batch_size,
            "seed": seed,
            "label_smoothing": 0.0,
            "initial_learning_rate": cfg.learning_rate,
            "weight_decay": cfg.weight_decay,
            "cosine_decay_steps": total_steps,
            "cosine_alpha": 0.01,
            "early_stopping_patience": 8,
            "num_parameters": n_params,
            "training_wall_time_sec": round(elapsed_sec, 2),
        },
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    with open(hist_out_path, "w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2, ensure_ascii=False)

    print(
        f"[✓] Finished training in {elapsed_sec:.1f}s | "
        f"Best Val Accuracy = {best_val_acc*100:.2f}% at Epoch {best_epoch_1idx}/{len(val_accs)}"
    )
    return history_payload["config"]


def plot_3way_risk_coverage(
    curves: Dict[str, Dict],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.5))

    specs = [
        ("mlp", COLOR_MLP, "-", "o"),
        ("st_005", COLOR_ST_005, "--", "s"),
        ("st_000", COLOR_ST_000, "-.", "^"),
    ]

    key_covs = {100.0, 98.0, 95.0, 90.0, 85.0, 80.0}
    ymax = 0.0
    for key, color, ls, mk in specs:
        c = curves[key]
        cov = c["cov_curve"]
        risk = c["risk_curve_pct"]
        mask = cov >= 0.80
        step = max(1, int(np.sum(mask) // 250))
        ax1.plot(
            cov[mask][::step] * 100.0,
            risk[mask][::step],
            color=color,
            linestyle=ls,
            linewidth=2.2,
            label=f"{c['label']} — AURC = {c['aurc']*1000:.3f}×10⁻³",
        )
        pts = [r for r in c["eq_cov"] if r["target_coverage_pct"] in key_covs]
        ymax = max(ymax, max(r["selective_error_rate_pct"] for r in pts))
        ax1.scatter(
            [r["actual_coverage_pct"] for r in pts],
            [r["selective_error_rate_pct"] for r in pts],
            color=color,
            marker=mk,
            s=48,
            zorder=5,
            edgecolors="white",
            linewidths=0.8,
        )

    ax1.set_title("A. Đường cong Risk–Coverage tại cùng Độ phủ (80%–100%)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Độ phủ mẫu được chấp nhận — Coverage (%)", fontsize=10.5)
    ax1.set_ylabel("Tỷ lệ lỗi trên mẫu chấp nhận — Error Rate (%)", fontsize=10.5)
    ax1.set_xlim(79.2, 100.8)
    ax1.set_ylim(-0.04, ymax * 1.20)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.7, frameon=True, framealpha=0.95)

    cov_ticks = [80.0, 85.0, 90.0, 95.0, 98.0, 100.0]
    x_pos = np.arange(len(cov_ticks), dtype=float)
    ymin = 100.0
    for key, color, ls, mk in specs:
        c = curves[key]
        mp = {r["target_coverage_pct"]: r for r in c["eq_cov"]}
        accs = [mp[cv]["accepted_accuracy_pct"] for cv in cov_ticks]
        ymin = min(ymin, min(accs))
        ax2.plot(
            x_pos,
            accs,
            linestyle=ls,
            marker=mk,
            color=color,
            linewidth=2.2,
            markersize=6.2,
            label=c["label"],
        )

    ax2.set_title("B. Độ chính xác chấp nhận tại cùng mức Độ phủ", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Độ phủ mục tiêu — Target Coverage (%)", fontsize=10.5)
    ax2.set_ylabel("Accepted Accuracy (%)", fontsize=10.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{int(cv)}%" for cv in cov_ticks], fontsize=9.8)
    ax2.set_xlim(-0.4, len(cov_ticks) - 0.6)
    ax2.set_ylim(ymin - 0.30, 100.25)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.7, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Đối sánh 3 mô hình trên 12.211 mẫu Test Hybrid: LandmarkMLP vs ST-Hybrid (ε = 0,05 & ε = 0)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_3way_reliability(
    models_cal: List[Dict],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), sharey=True)

    for ax, item in zip(axes, models_cal):
        ece_dict = item["ece"]
        brier_val = item["brier"]
        color = item["color"]
        style = item["style"]
        bins = ece_dict["bins"]
        width = 1.0 / ece_dict["n_bins"]

        ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.7, color=COLOR_DIAG, label="Lý tưởng (y = x)")

        centers = [b["bin_center"] for b in bins if b["count"] > 0]
        emp_accs = [b["empirical_accuracy"] for b in bins if b["count"] > 0]
        mean_confs = [b["mean_confidence"] for b in bins if b["count"] > 0]

        ax.bar(
            centers,
            emp_accs,
            width=width * 0.82,
            color=color,
            alpha=0.72,
            edgecolor="black",
            linewidth=0.65,
            label="Empirical Acc",
        )
        for c_x, acc_v, conf_v in zip(centers, emp_accs, mean_confs):
            low_v, high_v = min(acc_v, conf_v), max(acc_v, conf_v)
            ax.bar(
                c_x,
                high_v - low_v,
                bottom=low_v,
                width=width * 0.82,
                color="none",
                edgecolor=COLOR_GAP,
                hatch="///",
                linewidth=0.85,
            )
        ax.plot(mean_confs, emp_accs, style, color="#111111", linewidth=1.7, markersize=4.8, label="(Mean Conf, Acc)")

        info_txt = (
            f"ECE (15 bins) = {ece_dict['ece_pct']:.2f}%\n"
            f"MCE           = {ece_dict['mce_pct']:.2f}%\n"
            f"Brier Score   = {brier_val:.4f}\n"
            f"Conf / Acc    = {ece_dict['mean_confidence']*100:.2f}% / {ece_dict['empirical_accuracy']*100:.2f}%\n"
            f"Cov@0.95      = {item['cov_at_095']:.2f}%"
        )
        ax.text(
            0.04,
            0.96,
            info_txt,
            transform=ax.transAxes,
            fontsize=8.3,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.42", facecolor="#F8FAFC", edgecolor=color, linewidth=1.2, alpha=0.96),
        )
        ax.set_title(item["title"], fontsize=11.0, fontweight="bold", pad=10)
        ax.set_xlabel("Predicted Confidence", fontsize=10.2)
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.12)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)

    axes[0].set_ylabel("Empirical Accuracy", fontsize=10.2)
    fig.suptitle(
        "Biểu đồ Hiệu chuẩn Xác suất (Reliability Diagram 15 khoảng — N = 12.211 mẫu)",
        fontsize=12.8,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def build_markdown_report(rep: Dict) -> str:
    m_mlp = rep["models"]["mlp_bafc4548"]
    m_st005 = rep["models"]["st_hybrid_eps005_66fef8ef"]
    m_st000 = rep["models"]["st_hybrid_eps0"]

    sha_new8 = m_st000["sha256"][:8]
    mc_vs_mlp = rep["mcnemar_tests"]["eps0_vs_mlp"]
    mc_vs_005 = rep["mcnemar_tests"]["eps0_vs_st_eps005"]
    mc_005_vs_mlp = rep["mcnemar_tests"]["st_eps005_vs_mlp_reference"]

    lines = [
        "# KẾT QUẢ CHẠY BỔ SUNG HẬU KIỂM: `ST-HYBRID` VỚI `LABEL SMOOTHING ε = 0`",
        "",
        "## 1. Định danh Checkpoint & Kiểm chứng bảo toàn bản gốc (Bước 1 & Bước 2)",
        f"- **Checkpoint mới (`ST-Hybrid ε = 0`):** `{m_st000['checkpoint_path']}`",
        f"- **Mã băm `SHA256` đầy đủ:** `{m_st000['sha256']}` (**8 ký tự đầu:** `{sha_new8}`)",
        f"- **Cấu hình huấn luyện:** `{rep['training_info']['framework']}`, `seed = {rep['training_info']['seed']}`, "
        f"`epochs = {rep['training_info']['epochs_configured']}` (hội tụ tốt nhất tại `Epoch {rep['training_info']['best_epoch']}`, "
        f"`Val Accuracy = {rep['training_info']['best_val_accuracy']*100:.2f}%`), `batch_size = {rep['training_info']['batch_size']}`, "
        f"`AdamW (wd = 1e-4)`, `CosineDecay (1e-3, alpha = 0.01)`, `Light Skeleton Aug + Mirror 50%`, `label_smoothing = 0.0`.",
        f"- **Kiểm chứng không đụng chạm bản gốc:** `ST-Hybrid (ε = 0,05)` giữ nguyên `SHA256: {m_st005['sha256'][:8]}`; "
        f"`LandmarkMLP` giữ nguyên `SHA256: {m_mlp['sha256'][:8]}`; `test.csv` giữ nguyên `SHA256: {rep['dataset']['test_sha256'][:8]}`.",
        "",
        "---",
        "",
        "## 2. Bảng đối sánh 3 dòng chuẩn theo yêu cầu Báo cáo (Trên đúng `12.211` mẫu Test Hybrid)",
        "",
        "| Mô hình (Mã băm SHA256) | Accuracy (%) [Wilson 95% CI] | Lỗi / 12.211 | Macro F1 (%) | AURC (×10⁻³) ↓ | ECE 15-bin (%) ↓ | Brier ↓ | Cov@0,95 (%) | Webcam 368 (%) | McNemar `p` (vs MLP) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **LandmarkMLP** (`{m_mlp['sha256'][:8]}`) | **{m_mlp['e1_12211']['accuracy_pct']:.2f}%** [{m_mlp['e1_12211']['wilson_95_ci_pct'][0]:.2f}; {m_mlp['e1_12211']['wilson_95_ci_pct'][1]:.2f}] | {m_mlp['e1_12211']['errors']} | {m_mlp['e1_12211']['macro_f1_pct']:.2f}% | {m_mlp['e6']['aurc_x1e3']:.3f} | **{m_mlp['e6']['ece_pct']:.2f}%** | {m_mlp['e6']['brier_native']:.4f} | {m_mlp['e6']['cov_at_tau_095_pct']:.2f}% | {m_mlp['e4_webcam_368']['Webcam_Total']['orig_acc_pct']:.2f}% | *(Chuẩn cơ sở)* |",
        f"| **ST-Hybrid gốc, ε = 0,05** (`{m_st005['sha256'][:8]}`) | **{m_st005['e1_12211']['accuracy_pct']:.2f}%** [{m_st005['e1_12211']['wilson_95_ci_pct'][0]:.2f}; {m_st005['e1_12211']['wilson_95_ci_pct'][1]:.2f}] | {m_st005['e1_12211']['errors']} | {m_st005['e1_12211']['macro_f1_pct']:.2f}% | {m_st005['e6']['aurc_x1e3']:.3f} | {m_st005['e6']['ece_pct']:.2f}% | {m_st005['e6']['brier_native']:.4f} | {m_st005['e6']['cov_at_tau_095_pct']:.2f}% | {m_st005['e4_webcam_368']['Webcam_Total']['orig_acc_pct']:.2f}% | `p = {mc_005_vs_mlp['p_value_continuity_corrected']:.4f}` |",
        f"| **ST-Hybrid mới, ε = 0** (`{sha_new8}`)* | **{m_st000['e1_12211']['accuracy_pct']:.2f}%** [{m_st000['e1_12211']['wilson_95_ci_pct'][0]:.2f}; {m_st000['e1_12211']['wilson_95_ci_pct'][1]:.2f}] | {m_st000['e1_12211']['errors']} | {m_st000['e1_12211']['macro_f1_pct']:.2f}% | **{m_st000['e6']['aurc_x1e3']:.3f}** | **{m_st000['e6']['ece_pct']:.2f}%** | **{m_st000['e6']['brier_native']:.4f}** | **{m_st000['e6']['cov_at_tau_095_pct']:.2f}%** | {m_st000['e4_webcam_368']['Webcam_Total']['orig_acc_pct']:.2f}% | `p = {mc_vs_mlp['p_value_continuity_corrected']:.4f}` |",
        "",
        "> **Ghi chú minh bạch phương pháp luận (đưa trực tiếp vào báo cáo):** *Cấu hình $\\varepsilon = 0$ được lựa chọn để huấn luyện kiểm chứng sau khi quan sát kết quả thí nghiệm cắt bỏ đơn biến (Ablation `E5`) trên tập kiểm thử; do đó đây là **một lượt chạy bổ sung hậu kiểm (post-hoc follow-up run)** nhằm xác nhận cơ chế hiệu chuẩn trên đúng pipeline Keras chính thức, không phải giả thuyết thực nghiệm ấn định trước (pre-registered). Kiểm định chéo `LOSO 5-fold` không chạy lại cho bản $\\varepsilon = 0$ do giới hạn thời gian huấn luyện lặp 5 fold; độ trễ CPU (`E7`) giữ nguyên do kiến trúc và `442.397` tham số không thay đổi.*",
        "",
        "---",
        "",
        "## 3. Chi tiết hai phép kiểm định McNemar 2×2 (Bước 3 — `E1`)",
        "",
        f"1. **`ST-Hybrid mới (ε = 0, {sha_new8})` so với `LandmarkMLP (bafc4548)` trên `12.211` mẫu:**",
        f"   - Bảng chéo 2×2: cả hai cùng đúng `n_11 = {mc_vs_mlp['n_11_both_correct']}`, chỉ `MLP` đúng `n_10 = {mc_vs_mlp['n_10_ref_only_correct']}`, chỉ `ST-Hybrid (ε=0)` đúng `n_01 = {mc_vs_mlp['n_01_cand_only_correct']}`, cả hai cùng sai `n_00 = {mc_vs_mlp['n_00_both_wrong']}`.",
        f"   - Tổng cặp bất đồng: `{mc_vs_mlp['discordant_pairs']}` (chênh lệch ròng `{mc_vs_mlp['net_correct_diff_cand_minus_ref']:+d}` mẫu đúng cho `ST-Hybrid ε=0`).",
        f"   - Kiểm định McNemar hiệu chỉnh liên tục: **`χ² = {mc_vs_mlp['chi2_continuity_corrected']:.4f}`, `p = {mc_vs_mlp['p_value_continuity_corrected']:.4f}`** (nhị thức chính xác hai phía `p_exact = {mc_vs_mlp['p_value_exact_binomial']:.4f}`).",
        "",
        f"2. **`ST-Hybrid mới (ε = 0, {sha_new8})` so với `ST-Hybrid gốc (ε = 0,05, 66fef8ef)` trên `12.211` mẫu:**",
        f"   - Bảng chéo 2×2: cả hai cùng đúng `n_11 = {mc_vs_005['n_11_both_correct']}`, chỉ bản `ε=0,05` đúng `n_10 = {mc_vs_005['n_10_ref_only_correct']}`, chỉ bản `ε=0` đúng `n_01 = {mc_vs_005['n_01_cand_only_correct']}`, cả hai cùng sai `n_00 = {mc_vs_005['n_00_both_wrong']}`.",
        f"   - Tổng cặp bất đồng: `{mc_vs_005['discordant_pairs']}` (chênh lệch ròng `{mc_vs_005['net_correct_diff_cand_minus_ref']:+d}` mẫu đúng cho `ST-Hybrid ε=0`).",
        f"   - Kiểm định McNemar hiệu chỉnh liên tục: **`χ² = {mc_vs_005['chi2_continuity_corrected']:.4f}`, `p = {mc_vs_005['p_value_continuity_corrected']:.4f}`** (nhị thức chính xác hai phía `p_exact = {mc_vs_005['p_value_exact_binomial']:.4f}`).",
        "",
        f"3. **Đối xứng hai tay (`24.422` mẫu = `12.211` tay gốc + `12.211` lật gương):**",
        f"   - Tay gốc: `{m_st000['e1_12211']['accuracy_pct']:.2f}%` ({m_st000['e1_12211']['errors']} lỗi) | Lật gương: `{m_st000['e1_mirrored_12211']['accuracy_pct']:.2f}%` ({m_st000['e1_mirrored_12211']['errors']} lỗi) | Tổng hợp 2 tay: **`{m_st000['e1_combined_24422']['accuracy_pct']:.2f}%`** (Macro F1 = `{m_st000['e1_combined_24422']['macro_f1_pct']:.2f}%`).",
        "",
        "---",
        "",
        "## 4. Bảng chọn lọc tại cùng mức Độ phủ `80%–100%` (Bước 4 — `E6`)",
        "",
        "| Độ phủ mục tiêu | Số mẫu nhận | MLP Lỗi (Acc %, τ_eff) | ST-Hybrid ε=0,05 Lỗi (Acc %, τ_eff) | ST-Hybrid ε=0 Lỗi (Acc %, τ_eff) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]

    for r_m, r_005, r_000 in zip(
        m_mlp["e6"]["equal_coverage"],
        m_st005["e6"]["equal_coverage"],
        m_st000["e6"]["equal_coverage"],
    ):
        cov = int(r_m["target_coverage_pct"])
        k = r_m["accepted_samples"]
        lines.append(
            f"| **{cov}%** | {k:,} | "
            f"{r_m['accepted_errors']} ({r_m['accepted_accuracy_pct']:.2f}%, τ={r_m['effective_threshold_tau']:.3f}) | "
            f"{r_005['accepted_errors']} ({r_005['accepted_accuracy_pct']:.2f}%, τ={r_005['effective_threshold_tau']:.3f}) | "
            f"**{r_000['accepted_errors']} ({r_000['accepted_accuracy_pct']:.2f}%, τ={r_000['effective_threshold_tau']:.3f})** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Phân rã nguồn `ASL_Raw` & `Webcam 368 mẫu` theo 5 thành viên (Bước 5a — `E4`)",
        "",
        "| Nguồn / Thành viên | Số mẫu | LandmarkMLP (%) | ST-Hybrid ε=0,05 (%) | ST-Hybrid ε=0 (%) [Wilson 95% CI] |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ])

    order = ["ASL_Raw", "Webcam_Total", "Bao", "Dat", "Khai", "Tien", "Viet"]
    for k in order:
        b_m = m_mlp["e4_webcam_368"][k]
        b_5 = m_st005["e4_webcam_368"][k]
        b_0 = m_st000["e4_webcam_368"][k]
        lines.append(
            f"| **{b_0['display_name']}** | {b_0['n_samples']:,} | "
            f"{b_m['orig_acc_pct']:.2f}% | {b_5['orig_acc_pct']:.2f}% | "
            f"**{b_0['orig_acc_pct']:.2f}%** [{b_0['orig_wilson95_pct'][0]:.1f}; {b_0['orig_wilson95_pct'][1]:.1f}] |"
        )

    lines.append("")
    return "\n".join(lines)


def run_pipeline(epochs: int = 18, batch_size: int = 64, seed: int = 42, skip_train: bool = False) -> Dict:
    mlp_ckpt_path = MLP_DIR / "checkpoints" / "model1_mlp_best.pth"
    st_orig_ckpt_path = STHYBRID_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"
    st_eps0_ckpt_path = STHYBRID_DIR / "checkpoints" / "model_optimized_st_hybrid_eps0.keras"

    train_csv = DATA_DIR / "hybrid_manifest" / "train.csv"
    val_csv = DATA_DIR / "hybrid_manifest" / "val.csv"
    test_csv = DATA_DIR / "hybrid_manifest" / "test.csv"

    hist_out_path = COMP_REPORTS_DIR / "st_hybrid_eps0_training_history.json"
    json_out_path = COMP_REPORTS_DIR / "st_hybrid_eps0_followup_report.json"
    csv_out_path = COMP_REPORTS_DIR / "st_hybrid_eps0_predictions_12211.csv"
    md_out_path = COMP_REPORTS_DIR / "st_hybrid_eps0_followup_summary.md"

    rc_plot_path = COMP_PLOTS_DIR / "fig_risk_coverage_3way_eps0.png"
    ece_plot_path = COMP_PLOTS_DIR / "fig_reliability_diagram_3way_eps0.png"

    # Pre-flight integrity check
    hashes_before = verify_locked_artifacts_untouched(
        mlp_ckpt_path, st_orig_ckpt_path, train_csv, val_csv, test_csv
    )
    print(f"[✓] Pre-flight check passed: MLP={hashes_before['mlp_sha256'][:8]}, ST_orig={hashes_before['st_orig_sha256'][:8]}")

    # Step 1: Train new checkpoint (or reuse if --skip-train)
    if skip_train and st_eps0_ckpt_path.exists():
        print(f"[*] --skip-train active; reusing existing checkpoint: {st_eps0_ckpt_path}")
        if hist_out_path.exists():
            train_info = json.loads(hist_out_path.read_text(encoding="utf-8"))["config"]
        else:
            train_info = {"epochs_configured": epochs, "batch_size": batch_size, "seed": seed, "label_smoothing": 0.0}
    else:
        train_info = train_st_hybrid_eps0(
            ckpt_out_path=st_eps0_ckpt_path,
            hist_out_path=hist_out_path,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )

    # Post-train integrity check + Step 2: Lock new SHA256
    hashes_after = verify_locked_artifacts_untouched(
        mlp_ckpt_path, st_orig_ckpt_path, train_csv, val_csv, test_csv
    )
    assert hashes_before == hashes_after, "Locked artifact hash changed unexpectedly!"
    st_eps0_sha = sha256_file(st_eps0_ckpt_path)

    print("\n" + "=" * 76)
    print("STEP 2: LOCK NEW CHECKPOINT SHA256")
    print("=" * 76)
    print(f"  New ST-Hybrid (ε = 0) Path   : {st_eps0_ckpt_path}")
    print(f"  New ST-Hybrid (ε = 0) SHA256 : {st_eps0_sha} (prefix: {st_eps0_sha[:8]})")
    print(f"  Original ST-Hybrid (66fef8ef): UNTOUCHED ({hashes_after['st_orig_sha256'][:8]})")

    # Load test.csv -> exact 12,211 hand samples
    df_full = pd.read_csv(test_csv)
    nothing_mask = df_full["label"] == "nothing"
    df = df_full[~nothing_mask].copy().reset_index(drop=False).rename(columns={"index": "orig_test_row_idx"})
    df["sample_id"] = np.arange(len(df), dtype=int)
    df["member_clean"] = df["member"].fillna("ASL_Raw").astype(str)
    assert len(df) == 12211

    raw_63 = df[FEATURE_COLS].values.astype(np.float32)
    y_true_str = df["label"].values.astype(str)
    y_true_idx28 = np.array([HAND_CLASSES_28.index(lbl) for lbl in y_true_str], dtype=np.int64)
    y_true_idx29 = np.array([ASL_CLASSES_29.index(lbl) for lbl in y_true_str], dtype=np.int64)

    # Evaluate Model 1: LandmarkMLP (bafc4548)
    mlp_model, mlp_ckpt = load_mlp_checkpoint(mlp_ckpt_path)
    mlp_classes = list(mlp_ckpt["classes"])
    y_true_idx_mlp = np.array([mlp_classes.index(lbl) for lbl in y_true_str], dtype=np.int64)
    mlp_mean = np.array(mlp_ckpt["scaler_mean"], dtype=np.float32)
    mlp_scale = np.array(mlp_ckpt["scaler_scale"], dtype=np.float32)

    X_mlp_orig = normalize_mlp_max_abs(raw_63)
    X_mlp_mirr = mirror_flat_63(X_mlp_orig)
    probs_mlp_orig = predict_mlp_probs(mlp_model, X_mlp_orig, mlp_mean, mlp_scale)
    probs_mlp_mirr = predict_mlp_probs(mlp_model, X_mlp_mirr, mlp_mean, mlp_scale)
    pred_mlp_orig = np.array([mlp_classes[i] for i in np.argmax(probs_mlp_orig, axis=1)], dtype=object)
    pred_mlp_mirr = np.array([mlp_classes[i] for i in np.argmax(probs_mlp_mirr, axis=1)], dtype=object)
    conf_mlp = np.max(probs_mlp_orig, axis=1)
    corr_mlp = (pred_mlp_orig == y_true_str).astype(np.int64)

    # Prepare normalized landmarks for ST-Hybrid models
    raw_21_3 = raw_63.reshape(-1, 21, 3)
    X_st_orig = np.stack([normalize_12_9(lm) for lm in raw_21_3], axis=0).astype(np.float32)
    X_st_mirr = X_st_orig.copy()
    X_st_mirr[:, :, 0] = -X_st_mirr[:, :, 0]

    raw_full_21_3 = df_full[FEATURE_COLS].values.astype(np.float32).reshape(-1, 21, 3)
    X_st_full_12217 = np.stack([normalize_12_9(lm) for lm in raw_full_21_3], axis=0).astype(np.float32)

    # Evaluate Model 2a: Original ST-Hybrid (ε = 0.05, 66fef8ef)
    st_orig_model = load_st_hybrid_compat(str(st_orig_ckpt_path), num_classes=29)
    probs_st005_orig = st_orig_model.predict(X_st_orig, batch_size=256, verbose=0)
    probs_st005_mirr = st_orig_model.predict(X_st_mirr, batch_size=256, verbose=0)
    pred_st005_orig = np.array([ASL_CLASSES_29[i] for i in np.argmax(probs_st005_orig, axis=1)], dtype=object)
    pred_st005_mirr = np.array([ASL_CLASSES_29[i] for i in np.argmax(probs_st005_mirr, axis=1)], dtype=object)
    conf_st005 = np.max(probs_st005_orig, axis=1)
    corr_st005 = (pred_st005_orig == y_true_str).astype(np.int64)

    # Evaluate Model 2b: New ST-Hybrid (ε = 0.0) reloaded from serialized checkpoint
    st_eps0_model = load_st_hybrid_compat(str(st_eps0_ckpt_path), num_classes=29)
    probs_st000_orig = st_eps0_model.predict(X_st_orig, batch_size=256, verbose=0)
    probs_st000_mirr = st_eps0_model.predict(X_st_mirr, batch_size=256, verbose=0)
    pred_st000_orig = np.array([ASL_CLASSES_29[i] for i in np.argmax(probs_st000_orig, axis=1)], dtype=object)
    pred_st000_mirr = np.array([ASL_CLASSES_29[i] for i in np.argmax(probs_st000_mirr, axis=1)], dtype=object)
    conf_st000 = np.max(probs_st000_orig, axis=1)
    corr_st000 = (pred_st000_orig == y_true_str).astype(np.int64)

    probs_st000_full_12217 = st_eps0_model.predict(X_st_full_12217, batch_size=256, verbose=0)
    pred_st000_full_12217 = np.array([ASL_CLASSES_29[i] for i in np.argmax(probs_st000_full_12217, axis=1)], dtype=object)
    acc_st000_full_12217 = float(accuracy_score(df_full["label"].values.astype(str), pred_st000_full_12217))

    # Step 3: E1 Summary + Two Paired McNemar Tests
    print("\n" + "=" * 76)
    print("STEP 3: E1 UNIFIED EVALUATION ON 12,211 SAMPLES & PAIRED MCNEMAR TESTS")
    print("=" * 76)

    mcnemar_eps0_vs_mlp = compute_paired_mcnemar(
        corr_mlp, corr_st000, "LandmarkMLP (bafc4548)", f"ST-Hybrid ε=0 ({st_eps0_sha[:8]})"
    )
    mcnemar_eps0_vs_005 = compute_paired_mcnemar(
        corr_st005, corr_st000, "ST-Hybrid ε=0.05 (66fef8ef)", f"ST-Hybrid ε=0 ({st_eps0_sha[:8]})"
    )
    mcnemar_005_vs_mlp = compute_paired_mcnemar(
        corr_mlp, corr_st005, "LandmarkMLP (bafc4548)", "ST-Hybrid ε=0.05 (66fef8ef)"
    )

    # Step 4: E6 AURC, ECE 15-bin, Brier, Cov@0.95, Equal-Coverage 80-100%
    print("\n" + "=" * 76)
    print("STEP 4: E6 SELECTIVE PREDICTION (AURC) & CALIBRATION (ECE 15-BIN, BRIER)")
    print("=" * 76)

    target_coverages = [100.0, 98.0, 96.0, 95.0, 90.0, 85.0, 80.0]
    fixed_taus = [0.0, 0.60, 0.70, 0.80, 0.90, 0.95]
    hand28_in_mlp = [mlp_classes.index(c) for c in HAND_CLASSES_28]
    hand28_in_29 = [ASL_CLASSES_29.index(c) for c in HAND_CLASSES_28]

    def eval_e6_bundle(probs_native: np.ndarray, y_idx_native: np.ndarray, hand28_idx: List[int], conf: np.ndarray, corr: np.ndarray) -> Dict:
        aurc, cov_c, risk_c = compute_aurc_exact(conf, corr)
        eq_cov = evaluate_at_equal_coverages(conf, corr, target_coverages)
        fx_tau = evaluate_at_fixed_thresholds(conf, corr, fixed_taus)
        cov_095_row = next(r for r in fx_tau if abs(r["threshold_tau"] - 0.95) < 1e-9)
        ece_d = compute_ece_and_bins(conf, corr, n_bins=15)
        brier_nat, nll_nat = compute_brier_and_nll(probs_native, y_idx_native)
        p28 = probs_native[:, hand28_idx]
        p28_renorm = p28 / np.clip(np.sum(p28, axis=1, keepdims=True), 1e-12, None)
        brier_28, nll_28 = compute_brier_and_nll(p28_renorm, y_true_idx28)
        return {
            "aurc": aurc,
            "aurc_x1e3": round(aurc * 1000.0, 4),
            "ece_pct": ece_d["ece_pct"],
            "mce_pct": ece_d["mce_pct"],
            "mean_confidence_pct": round(ece_d["mean_confidence"] * 100.0, 4),
            "empirical_accuracy_pct": round(ece_d["empirical_accuracy"] * 100.0, 4),
            "overconfidence_signed_pct": round(ece_d["overconfidence_signed"] * 100.0, 4),
            "brier_native": round(brier_nat, 6),
            "brier_28class_renorm": round(brier_28, 6),
            "nll_native": round(nll_nat, 6),
            "nll_28class_renorm": round(nll_28, 6),
            "cov_at_tau_095_pct": cov_095_row["coverage_pct"],
            "acc_at_tau_095_pct": cov_095_row["accepted_accuracy_pct"],
            "errors_at_tau_095": cov_095_row["accepted_errors"],
            "equal_coverage": eq_cov,
            "fixed_thresholds": fx_tau,
            "ece_detail": ece_d,
            "_cov_curve": cov_c,
            "_risk_curve_pct": risk_c,
        }

    e6_mlp = eval_e6_bundle(probs_mlp_orig, y_true_idx_mlp, hand28_in_mlp, conf_mlp, corr_mlp)
    e6_st005 = eval_e6_bundle(probs_st005_orig, y_true_idx29, hand28_in_29, conf_st005, corr_st005)
    e6_st000 = eval_e6_bundle(probs_st000_orig, y_true_idx29, hand28_in_29, conf_st000, corr_st000)

    # Generate 3-way 300-DPI plots (leaving existing 2-way plots untouched)
    plot_3way_risk_coverage(
        {
            "mlp": {
                "label": "LandmarkMLP (bafc4548)",
                "aurc": e6_mlp["aurc"],
                "cov_curve": e6_mlp.pop("_cov_curve"),
                "risk_curve_pct": e6_mlp.pop("_risk_curve_pct"),
                "eq_cov": e6_mlp["equal_coverage"],
            },
            "st_005": {
                "label": "ST-Hybrid gốc (ε = 0,05, 66fef8ef)",
                "aurc": e6_st005["aurc"],
                "cov_curve": e6_st005.pop("_cov_curve"),
                "risk_curve_pct": e6_st005.pop("_risk_curve_pct"),
                "eq_cov": e6_st005["equal_coverage"],
            },
            "st_000": {
                "label": f"ST-Hybrid mới (ε = 0, {st_eps0_sha[:8]})",
                "aurc": e6_st000["aurc"],
                "cov_curve": e6_st000.pop("_cov_curve"),
                "risk_curve_pct": e6_st000.pop("_risk_curve_pct"),
                "eq_cov": e6_st000["equal_coverage"],
            },
        },
        rc_plot_path,
    )
    plot_3way_reliability(
        [
            {
                "title": "A. LandmarkMLP (bafc4548, ε = 0)",
                "ece": e6_mlp["ece_detail"],
                "brier": e6_mlp["brier_native"],
                "cov_at_095": e6_mlp["cov_at_tau_095_pct"],
                "color": COLOR_MLP,
                "style": "o-",
            },
            {
                "title": "B. ST-Hybrid gốc (66fef8ef, ε = 0,05)",
                "ece": e6_st005["ece_detail"],
                "brier": e6_st005["brier_native"],
                "cov_at_095": e6_st005["cov_at_tau_095_pct"],
                "color": COLOR_ST_005,
                "style": "s--",
            },
            {
                "title": f"C. ST-Hybrid mới ({st_eps0_sha[:8]}, ε = 0)",
                "ece": e6_st000["ece_detail"],
                "brier": e6_st000["brier_native"],
                "cov_at_095": e6_st000["cov_at_tau_095_pct"],
                "color": COLOR_ST_000,
                "style": "^-.",
            },
        ],
        ece_plot_path,
    )

    # Step 5a: E4 Webcam 368 + 5-member breakdown
    member_order = ["ASL_Raw", "Webcam_Total", "Bao", "Dat", "Khai", "Tien", "Viet"]
    member_display_vi = {
        "ASL_Raw": "ASL_Raw (Kaggle)",
        "Webcam_Total": "Tổng Webcam (5 thành viên)",
        "Bao": "Ngô Gia Bảo",
        "Dat": "Nguyễn Minh Đạt",
        "Khai": "Phạm Quang Khải",
        "Tien": "Võ Duy Tiến",
        "Viet": "Trịnh Nguyễn Hoàng Việt",
    }

    def compute_member_breakdown(pred_o: np.ndarray, pred_m: np.ndarray) -> Dict[str, Dict]:
        out = {}
        for key in member_order:
            if key == "ASL_Raw":
                mask = (df["member_clean"] == "ASL_Raw").values
            elif key == "Webcam_Total":
                mask = (df["member_clean"] != "ASL_Raw").values
            else:
                mask = (df["member_clean"] == key).values
            yt = y_true_str[mask]
            po = pred_o[mask]
            pm = pred_m[mask]
            n_sub = int(np.sum(mask))
            co = int(np.sum(yt == po))
            cm_cnt = int(np.sum(yt == pm))
            out[key] = {
                "display_name": member_display_vi[key],
                "n_samples": n_sub,
                "orig_correct": co,
                "orig_errors": n_sub - co,
                "orig_acc_pct": round(co / n_sub * 100.0, 2),
                "orig_wilson95_pct": [round(x * 100.0, 2) for x in wilson_ci_95(co, n_sub)],
                "mirror_acc_pct": round(cm_cnt / n_sub * 100.0, 2),
                "combined_2hand_acc_pct": round((co + cm_cnt) / (2 * n_sub) * 100.0, 2),
                "macro_f1_pct": round(float(f1_score(yt, po, labels=HAND_CLASSES_28, average="macro", zero_division=0)) * 100.0, 2),
            }
        return out

    mb_mlp = compute_member_breakdown(pred_mlp_orig, pred_mlp_mirr)
    mb_st005 = compute_member_breakdown(pred_st005_orig, pred_st005_mirr)
    mb_st000 = compute_member_breakdown(pred_st000_orig, pred_st000_mirr)

    webcam_mask = (df["member_clean"] != "ASL_Raw").values
    mcnemar_webcam_vs_mlp = compute_paired_mcnemar(
        corr_mlp[webcam_mask], corr_st000[webcam_mask], "LandmarkMLP", f"ST-Hybrid ε=0 ({st_eps0_sha[:8]})"
    )
    mcnemar_webcam_vs_005 = compute_paired_mcnemar(
        corr_st005[webcam_mask], corr_st000[webcam_mask], "ST-Hybrid ε=0.05", f"ST-Hybrid ε=0 ({st_eps0_sha[:8]})"
    )

    # Save aligned per-sample CSV
    pred_df = pd.DataFrame({
        "sample_id": df["sample_id"].values,
        "orig_test_row_idx": df["orig_test_row_idx"].values,
        "source_file": df["source_file"].values,
        "member": df["member_clean"].values,
        "y_true": y_true_str,
        "pred_mlp": pred_mlp_orig,
        "prob_mlp": np.round(conf_mlp, 6),
        "pred_st_eps005": pred_st005_orig,
        "prob_st_eps005": np.round(conf_st005, 6),
        "pred_st_eps0": pred_st000_orig,
        "prob_st_eps0": np.round(conf_st000, 6),
        "correct_mlp": corr_mlp,
        "correct_st_eps005": corr_st005,
        "correct_st_eps0": corr_st000,
    })
    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(csv_out_path, index=False)

    per_class_st000 = compute_per_class_table(y_true_str, pred_st000_orig, HAND_CLASSES_28)

    report = {
        "experiment": "st_hybrid_epsilon_0_posthoc_followup",
        "methodological_note": (
            "Post-hoc follow-up run: label_smoothing = 0.0 was selected after observing "
            "Ablation E5 results on the test set. Original ST-Hybrid checkpoint (66fef8ef, "
            "label_smoothing = 0.05) and LandmarkMLP (bafc4548) remain untouched. "
            "LOSO 5-fold retraining was omitted due to 5x training time cost; E7 CPU latency "
            "is unchanged because architecture and parameter count (442,397) are identical."
        ),
        "dataset": {
            "train_rows": 30538,
            "val_rows": 18323,
            "test_total_rows": 12217,
            "test_hand_rows": 12211,
            "webcam_test_hand_rows": 368,
            **hashes_after,
        },
        "training_info": train_info,
        "models": {
            "mlp_bafc4548": {
                "checkpoint_path": str(mlp_ckpt_path.relative_to(REPO_ROOT)),
                "sha256": hashes_after["mlp_sha256"],
                "e1_12211": compute_summary_metrics(y_true_str, pred_mlp_orig, HAND_CLASSES_28),
                "e1_mirrored_12211": compute_summary_metrics(y_true_str, pred_mlp_mirr, HAND_CLASSES_28),
                "e1_combined_24422": compute_summary_metrics(
                    np.concatenate([y_true_str, y_true_str]),
                    np.concatenate([pred_mlp_orig, pred_mlp_mirr]),
                    HAND_CLASSES_28,
                ),
                "e6": e6_mlp,
                "e4_webcam_368": mb_mlp,
            },
            "st_hybrid_eps005_66fef8ef": {
                "checkpoint_path": str(st_orig_ckpt_path.relative_to(REPO_ROOT)),
                "sha256": hashes_after["st_orig_sha256"],
                "e1_12211": compute_summary_metrics(y_true_str, pred_st005_orig, HAND_CLASSES_28),
                "e1_mirrored_12211": compute_summary_metrics(y_true_str, pred_st005_mirr, HAND_CLASSES_28),
                "e1_combined_24422": compute_summary_metrics(
                    np.concatenate([y_true_str, y_true_str]),
                    np.concatenate([pred_st005_orig, pred_st005_mirr]),
                    HAND_CLASSES_28,
                ),
                "e6": e6_st005,
                "e4_webcam_368": mb_st005,
            },
            "st_hybrid_eps0": {
                "checkpoint_path": str(st_eps0_ckpt_path.relative_to(REPO_ROOT)),
                "sha256": st_eps0_sha,
                "full_12217_29class_accuracy_pct": round(acc_st000_full_12217 * 100.0, 4),
                "predicted_nothing_on_12211_hand_samples": int(np.sum(pred_st000_orig == "nothing")),
                "e1_12211": compute_summary_metrics(y_true_str, pred_st000_orig, HAND_CLASSES_28),
                "e1_mirrored_12211": compute_summary_metrics(y_true_str, pred_st000_mirr, HAND_CLASSES_28),
                "e1_combined_24422": compute_summary_metrics(
                    np.concatenate([y_true_str, y_true_str]),
                    np.concatenate([pred_st000_orig, pred_st000_mirr]),
                    HAND_CLASSES_28,
                ),
                "e6": e6_st000,
                "e4_webcam_368": mb_st000,
                "per_class_28_12211": per_class_st000,
                "top_confused_pairs": top_confused_pairs(y_true_str, pred_st000_orig, HAND_CLASSES_28),
            },
        },
        "mcnemar_tests": {
            "eps0_vs_mlp": mcnemar_eps0_vs_mlp,
            "eps0_vs_st_eps005": mcnemar_eps0_vs_005,
            "st_eps005_vs_mlp_reference": mcnemar_005_vs_mlp,
            "webcam_368_eps0_vs_mlp": mcnemar_webcam_vs_mlp,
            "webcam_368_eps0_vs_st_eps005": mcnemar_webcam_vs_005,
        },
        "artifacts": {
            "new_checkpoint": str(st_eps0_ckpt_path),
            "training_history_json": str(hist_out_path),
            "report_json": str(json_out_path),
            "predictions_csv": str(csv_out_path),
            "summary_markdown": str(md_out_path),
            "plot_risk_coverage_3way": str(rc_plot_path),
            "plot_reliability_3way": str(ece_plot_path),
        },
    }

    with open(json_out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_text = build_markdown_report(report)
    md_out_path.write_text(md_text, encoding="utf-8")

    print("\n" + "=" * 76)
    print("FINAL 3-ROW COMPARISON SUMMARY (N = 12,211)")
    print("=" * 76)
    for tag, key, p_str in [
        ("LandmarkMLP (bafc4548)      ", "mlp_bafc4548", "baseline"),
        ("ST-Hybrid ε=0.05 (66fef8ef) ", "st_hybrid_eps005_66fef8ef", f"p={mcnemar_005_vs_mlp['p_value_continuity_corrected']:.4f}"),
        (f"ST-Hybrid ε=0.00 ({st_eps0_sha[:8]}) ", "st_hybrid_eps0", f"p={mcnemar_eps0_vs_mlp['p_value_continuity_corrected']:.4f}"),
    ]:
        m = report["models"][key]
        print(
            f"  {tag} | Acc={m['e1_12211']['accuracy_pct']:6.2f}% ({m['e1_12211']['errors']:3d} err) "
            f"| F1={m['e1_12211']['macro_f1_pct']:6.2f}% | AURC={m['e6']['aurc_x1e3']:.3f}e-3 "
            f"| ECE={m['e6']['ece_pct']:5.2f}% | Cov@0.95={m['e6']['cov_at_tau_095_pct']:5.2f}% "
            f"| Web368={m['e4_webcam_368']['Webcam_Total']['orig_acc_pct']:5.2f}% | {p_str}"
        )
    print(
        f"\n  McNemar (ε=0 vs ε=0.05): n10={mcnemar_eps0_vs_005['n_10_ref_only_correct']}, "
        f"n01={mcnemar_eps0_vs_005['n_01_cand_only_correct']}, "
        f"chi2={mcnemar_eps0_vs_005['chi2_continuity_corrected']:.4f}, "
        f"p={mcnemar_eps0_vs_005['p_value_continuity_corrected']:.4f}"
    )
    print(f"[✓] Saved JSON report     -> {json_out_path}")
    print(f"[✓] Saved Markdown report -> {md_out_path}")
    print(f"[✓] Saved 300-DPI plots   -> {rc_plot_path} & {ece_plot_path}")
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train & evaluate ST-Hybrid with label_smoothing = 0.0 (post-hoc follow-up).")
    p.add_argument("--epochs", type=int, default=18, help="Number of training epochs (default: 18, matching train_optimized.py).")
    p.add_argument("--batch-size", type=int, default=64, help="Training batch size (default: 64, matching train_optimized.py).")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--skip-train", action="store_true", help="Skip training and evaluate existing model_optimized_st_hybrid_eps0.keras.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, skip_train=args.skip_train)
