#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 1.2 — Equal-Coverage Risk–Coverage Curve, AURC, ECE (15 bins), Brier Score & 300 DPI Plots
================================================================================================
Uses exact aligned predictions and probabilities on the 12,211 Hybrid test samples from Task 1.1:
1. Evaluates Selective Prediction at fixed Equal Coverage levels:
   Coverage = [100%, 98%, 96%, 95%, 90%, 85%, 80%]
   (selecting top-k most confident samples per model) -> Accepted Accuracy, Error Rate (Selective Risk),
   effective threshold tau_eff, and exact sample-level AURC (Area Under Risk-Coverage Curve).
2. Computes Expected Calibration Error (ECE, 15 equal-width bins), Maximum Calibration Error (MCE),
   Negative Log-Likelihood (NLL), and Multi-class Brier Score for LandmarkMLP (bafc4548) and ST-Hybrid.
3. Exports two 300 DPI publication-ready figures (Okabe-Ito colorblind-safe palette, distinct line styles
   and markers for grayscale printing, zero overlapping annotations/legends):
   - `fig_risk_coverage_equal_cov.png`
   - `fig_reliability_diagram_ece.png`
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

# Okabe-Ito colorblind-safe palette
COLOR_MLP = "#0072B2"   # Strong Blue
COLOR_ST = "#009E73"    # Bluish Green
COLOR_DIAG = "#555555"  # Neutral Dark Gray
COLOR_GAP = "#D55E00"   # Vermilion


def compute_aurc_exact(confidences: np.ndarray, correct: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Exact Geifman & El-Yaniv (2017) Area Under Risk-Coverage Curve:
    Sort samples descending by confidence; at prefix k = 1..N, coverage_k = k / N,
    selective_risk_k = (k - cum_correct_k) / k.
    AURC = mean_{k=1..N}(selective_risk_k).
    Returns (aurc, coverages, risks_pct).
    """
    n = len(confidences)
    # Stable sort descending by confidence
    order = np.argsort(-confidences, kind="mergesort")
    sorted_corr = correct[order].astype(np.float64)
    ks = np.arange(1, n + 1, dtype=np.float64)
    cum_errors = ks - np.cumsum(sorted_corr)
    risks = cum_errors / ks  # selective error rate in [0, 1]
    coverages = ks / n
    aurc = float(np.mean(risks))
    return aurc, coverages, risks * 100.0


def evaluate_at_equal_coverages(
    confidences: np.ndarray,
    correct: np.ndarray,
    coverages_pct: List[float],
) -> List[Dict]:
    n = len(confidences)
    order = np.argsort(-confidences, kind="mergesort")
    sorted_conf = confidences[order]
    sorted_corr = correct[order]

    rows = []
    for cov_pct in coverages_pct:
        k = max(1, min(n, int(round(n * (cov_pct / 100.0)))))
        sub_corr = sorted_corr[:k]
        n_corr = int(np.sum(sub_corr))
        n_err = int(k - n_corr)
        acc = n_corr / k
        err = n_err / k
        tau_eff = float(sorted_conf[k - 1])
        rows.append({
            "target_coverage_pct": float(cov_pct),
            "actual_coverage_pct": round(k / n * 100.0, 4),
            "accepted_samples": int(k),
            "rejected_samples": int(n - k),
            "effective_threshold_tau": round(tau_eff, 6),
            "accepted_correct": n_corr,
            "accepted_errors": n_err,
            "accepted_accuracy_pct": round(acc * 100.0, 4),
            "selective_error_rate_pct": round(err * 100.0, 4),
        })
    return rows


def evaluate_at_fixed_thresholds(
    confidences: np.ndarray,
    correct: np.ndarray,
    thresholds: List[float],
) -> List[Dict]:
    n = len(confidences)
    rows = []
    for tau in thresholds:
        mask = confidences >= tau if tau > 0 else np.ones(n, dtype=bool)
        k = int(np.sum(mask))
        n_corr = int(np.sum(correct[mask])) if k > 0 else 0
        n_err = int(k - n_corr)
        acc = (n_corr / k) if k > 0 else 0.0
        err = (n_err / k) if k > 0 else 0.0
        rows.append({
            "threshold_tau": float(tau),
            "coverage_pct": round(k / n * 100.0, 4),
            "rejected_pct": round((n - k) / n * 100.0, 4),
            "accepted_samples": k,
            "accepted_errors": n_err,
            "accepted_accuracy_pct": round(acc * 100.0, 4),
            "selective_error_rate_pct": round(err * 100.0, 4),
        })
    return rows


def compute_ece_and_bins(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> Dict:
    """Computes 15-bin Expected Calibration Error (ECE) and bin statistics."""
    n = len(confidences)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    bins_data = []

    for b in range(n_bins):
        low, high = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(correct[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (cnt / n) * gap
            mce = max(mce, gap)
        else:
            avg_conf = float(0.5 * (low + high))
            avg_acc = None
            gap = 0.0
        bins_data.append({
            "bin_index": b + 1,
            "bin_low": round(float(low), 4),
            "bin_high": round(float(high), 4),
            "bin_center": round(float(0.5 * (low + high)), 4),
            "count": cnt,
            "fraction": round(cnt / n, 6),
            "mean_confidence": round(avg_conf, 6) if cnt > 0 else None,
            "empirical_accuracy": round(avg_acc, 6) if avg_acc is not None else None,
            "abs_calibration_gap": round(float(gap), 6),
        })

    return {
        "n_bins": n_bins,
        "ece": float(ece),
        "ece_pct": round(float(ece) * 100.0, 4),
        "mce": float(mce),
        "mce_pct": round(float(mce) * 100.0, 4),
        "mean_confidence": float(np.mean(confidences)),
        "empirical_accuracy": float(np.mean(correct)),
        "overconfidence_signed": float(np.mean(confidences) - np.mean(correct)),
        "bins": bins_data,
    }


def compute_brier_and_nll(probs: np.ndarray, y_true_idx: np.ndarray) -> Tuple[float, float]:
    n, k = probs.shape
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), y_true_idx] = 1.0
    brier = float(np.mean(np.sum((probs.astype(np.float64) - one_hot) ** 2, axis=1)))
    true_probs = np.clip(probs[np.arange(n), y_true_idx].astype(np.float64), 1e-12, 1.0)
    nll = float(-np.mean(np.log(true_probs)))
    return brier, nll


def plot_risk_coverage(
    cov_mlp: np.ndarray,
    risk_mlp_pct: np.ndarray,
    aurc_mlp: float,
    eq_mlp: List[Dict],
    cov_st: np.ndarray,
    risk_st_pct: np.ndarray,
    aurc_st: float,
    eq_st: List[Dict],
    save_paths: List[Path],
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    # Subsample dense curves cleanly on [50%, 100%] and zoom [80%, 100%]
    mask_50_m = cov_mlp >= 0.50
    mask_50_s = cov_st >= 0.50

    # Panel A: Selective Error Rate (%) vs Coverage (%) on [80%, 100%] (primary benchmark range)
    mask_80_m = cov_mlp >= 0.80
    mask_80_s = cov_st >= 0.80
    step_m = max(1, int(np.sum(mask_80_m) // 250))
    step_s = max(1, int(np.sum(mask_80_s) // 250))

    ax1.plot(
        cov_mlp[mask_80_m][::step_m] * 100.0,
        risk_mlp_pct[mask_80_m][::step_m],
        color=COLOR_MLP,
        linestyle="-",
        linewidth=2.3,
        label=f"Model 1: LandmarkMLP (bafc4548) — AURC = {aurc_mlp*1000:.3f}×10⁻³",
    )
    ax1.plot(
        cov_st[mask_80_s][::step_s] * 100.0,
        risk_st_pct[mask_80_s][::step_s],
        color=COLOR_ST,
        linestyle="--",
        linewidth=2.3,
        label=f"Model 2: ST-Hybrid (Label Smooth 0.05) — AURC = {aurc_st*1000:.3f}×10⁻³",
    )

    # Mark exact fixed coverage checkpoints [100, 98, 95, 90, 85, 80]
    key_covs = {100.0, 98.0, 95.0, 90.0, 85.0, 80.0}
    pts_m = [r for r in eq_mlp if r["target_coverage_pct"] in key_covs]
    pts_s = [r for r in eq_st if r["target_coverage_pct"] in key_covs]

    ax1.scatter(
        [r["actual_coverage_pct"] for r in pts_m],
        [r["selective_error_rate_pct"] for r in pts_m],
        color=COLOR_MLP,
        marker="o",
        s=52,
        zorder=5,
        edgecolors="white",
        linewidths=0.8,
    )
    ax1.scatter(
        [r["actual_coverage_pct"] for r in pts_s],
        [r["selective_error_rate_pct"] for r in pts_s],
        color=COLOR_ST,
        marker="s",
        s=52,
        zorder=5,
        edgecolors="white",
        linewidths=0.8,
    )

    ax1.set_title("A. Đường cong Risk–Coverage tại cùng Độ phủ (80%–100%)", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_xlabel("Độ phủ mẫu được chấp nhận — Coverage (%)", fontsize=10.5)
    ax1.set_ylabel("Tỷ lệ lỗi trên mẫu chấp nhận — Error Rate (%)", fontsize=10.5)
    ax1.set_xlim(79.2, 100.8)
    ymax = max(max(r["selective_error_rate_pct"] for r in pts_m), max(r["selective_error_rate_pct"] for r in pts_s)) * 1.18
    ax1.set_ylim(-0.04, ymax)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=9.2, frameon=True, framealpha=0.95)

    # Panel B: Accepted Accuracy (%) at Equal Coverage levels [80, 85, 90, 95, 98, 100] (evenly spaced ticks for clarity)
    cov_ticks = [80.0, 85.0, 90.0, 95.0, 98.0, 100.0]
    x_pos = np.arange(len(cov_ticks), dtype=float)
    map_m = {r["target_coverage_pct"]: r for r in eq_mlp}
    map_s = {r["target_coverage_pct"]: r for r in eq_st}

    acc_m = [map_m[c]["accepted_accuracy_pct"] for c in cov_ticks]
    acc_s = [map_s[c]["accepted_accuracy_pct"] for c in cov_ticks]

    ax2.plot(
        x_pos,
        acc_m,
        "o-",
        color=COLOR_MLP,
        linewidth=2.3,
        markersize=6.5,
        label="Model 1: LandmarkMLP (không Label Smoothing)",
    )
    ax2.plot(
        x_pos,
        acc_s,
        "s--",
        color=COLOR_ST,
        linewidth=2.3,
        markersize=6.5,
        label="Model 2: ST-Hybrid (Label Smoothing ε = 0.05)",
    )

    white_halo = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82)
    for idx_x, c_val in enumerate(cov_ticks):
        if c_val not in {80.0, 90.0, 95.0, 98.0, 100.0}:
            continue
        ym = map_m[c_val]["accepted_accuracy_pct"]
        ys = map_s[c_val]["accepted_accuracy_pct"]
        em = map_m[c_val]["accepted_errors"]
        es = map_s[c_val]["accepted_errors"]
        ax2.annotate(
            f"{ys:.2f}% ({es})",
            xy=(idx_x, ys),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            color=COLOR_ST,
            fontweight="bold",
            bbox=white_halo,
        )
        ax2.annotate(
            f"{ym:.2f}% ({em})",
            xy=(idx_x, ym),
            xytext=(0, -15),
            textcoords="offset points",
            ha="center",
            fontsize=8.0,
            color=COLOR_MLP,
            bbox=white_halo,
        )

    ax2.set_title("B. Accepted Accuracy (%) & Số lỗi tại cùng Độ phủ", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_xlabel("Độ phủ cố định — Target Coverage (%)", fontsize=10.5)
    ax2.set_ylabel("Accepted Accuracy (%)", fontsize=10.5)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{int(c)}%" for c in cov_ticks], fontsize=9.8)
    ax2.set_xlim(-0.45, len(cov_ticks) - 0.50)
    ymin = min(min(acc_m), min(acc_s)) - 0.35
    ax2.set_ylim(ymin, 100.32)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=9.0, frameon=True, framealpha=0.95)

    fig.suptitle(
        "Đối sánh Chọn lọc có Từ chối (Selective Prediction) trên cùng 12.211 mẫu Test Hybrid",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    ece_mlp: Dict,
    brier_mlp: float,
    ece_st: Dict,
    brier_st: float,
    save_paths: List[Path],
):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.6), sharey=True)

    configs = [
        (
            axes[0],
            ece_mlp,
            brier_mlp,
            "A. Model 1: LandmarkMLP (Cross-Entropy chuẩn)",
            COLOR_MLP,
            "o-",
        ),
        (
            axes[1],
            ece_st,
            brier_st,
            "B. Model 2: ST-Hybrid (Label Smoothing ε = 0.05)",
            COLOR_ST,
            "s--",
        ),
    ]

    for ax, ece_dict, brier_val, title, color, style in configs:
        bins = ece_dict["bins"]
        width = 1.0 / ece_dict["n_bins"]

        # Perfect calibration diagonal
        ax.plot([0, 1], [0, 1], linestyle=":", linewidth=1.8, color=COLOR_DIAG, label="Hiệu chuẩn lý tưởng (y = x)")

        centers = [b["bin_center"] for b in bins if b["count"] > 0]
        emp_accs = [b["empirical_accuracy"] for b in bins if b["count"] > 0]
        mean_confs = [b["mean_confidence"] for b in bins if b["count"] > 0]
        counts = [b["count"] for b in bins if b["count"] > 0]

        # Empirical accuracy bars
        ax.bar(
            centers,
            emp_accs,
            width=width * 0.82,
            color=color,
            alpha=0.72,
            edgecolor="black",
            linewidth=0.7,
            label="Độ chính xác thực nghiệm (Empirical Acc)",
        )

        # Calibration gap hatched overlay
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
                linewidth=0.9,
            )

        # Mean confidence curve
        ax.plot(
            mean_confs,
            emp_accs,
            style,
            color="#111111",
            linewidth=1.8,
            markersize=5.0,
            label="Đường nối tâm (Mean Conf, Acc)",
        )

        # Summary metrics box in upper-left empty space (x < 0.48, y in [0.64, 0.98])
        signed_gap = ece_dict["overconfidence_signed"]
        if abs(signed_gap) < 0.005:
            direction_str = "Well-calibrated (Cân bằng tốt)"
        elif signed_gap > 0:
            direction_str = "Overconfident (Tự tin cao)"
        else:
            direction_str = "Underconfident (Label Smooth)"

        info_txt = (
            f"ECE (15 bins) = {ece_dict['ece_pct']:.2f}%\n"
            f"MCE           = {ece_dict['mce_pct']:.2f}%\n"
            f"Brier Score   = {brier_val:.4f}\n"
            f"Mean Conf / Acc: {ece_dict['mean_confidence']*100:.2f}% / {ece_dict['empirical_accuracy']*100:.2f}%\n"
            f"Trạng thái: {direction_str}"
        )
        ax.text(
            0.03,
            0.97,
            info_txt,
            transform=ax.transAxes,
            fontsize=8.5,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor=color, linewidth=1.3, alpha=0.96),
        )

        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Độ tin cậy dự đoán — Predicted Confidence", fontsize=10.5)
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.12)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", fontsize=8.6, frameon=True, framealpha=0.95)

    axes[0].set_ylabel("Độ chính xác thực nghiệm — Empirical Accuracy", fontsize=10.5)
    fig.suptitle(
        "Biểu đồ Độ tin cậy & Hiệu chuẩn Xác suất (Reliability Diagram — 15 Bins, N = 12.211 mẫu)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_task_1_2() -> Dict:
    print("=" * 72)
    print("TASK 1.2: EQUAL-COVERAGE RISK-COVERAGE & ECE RELIABILITY DIAGRAM")
    print("=" * 72)

    pred_csv = OUTPUT_DIR / "unified_landmark_predictions_12211.csv"
    npz_path = OUTPUT_DIR / "unified_landmark_probs_12211.npz"
    if not pred_csv.exists() or not npz_path.exists():
        raise FileNotFoundError("Run Task 1.1 first to generate unified_landmark_predictions_12211.csv & .npz")

    data = np.load(npz_path, allow_pickle=True)
    classes_28 = list(data["classes_28"])
    classes_29 = list(data["classes_29"])
    mlp_classes = list(data["mlp_classes"])
    y_true_str = data["y_true_str"].astype(str)
    y_true_idx28 = data["y_true_idx28"].astype(np.int64)
    y_true_idx29 = np.array([classes_29.index(lbl) for lbl in y_true_str], dtype=np.int64)
    y_true_idx_mlp = np.array([mlp_classes.index(lbl) for lbl in y_true_str], dtype=np.int64)

    probs_mlp_raw = data["probs_mlp_raw"]
    probs_mlp_28_renorm = data["probs_mlp_28_renorm"]
    probs_st_29 = data["probs_st_29"]
    probs_st_28_renorm = data["probs_st_28_renorm"]

    conf_mlp = np.max(probs_mlp_raw, axis=1)
    pred_mlp_str = np.array([mlp_classes[i] for i in np.argmax(probs_mlp_raw, axis=1)], dtype=object)
    corr_mlp = (pred_mlp_str == y_true_str).astype(np.int64)

    conf_st = np.max(probs_st_29, axis=1)
    pred_st_str = np.array([classes_29[i] for i in np.argmax(probs_st_29, axis=1)], dtype=object)
    corr_st = (pred_st_str == y_true_str).astype(np.int64)

    # 1. AURC + Equal Coverage evaluation
    target_coverages = [100.0, 98.0, 96.0, 95.0, 90.0, 85.0, 80.0]
    aurc_mlp, cov_curve_mlp, risk_curve_mlp = compute_aurc_exact(conf_mlp, corr_mlp)
    aurc_st, cov_curve_st, risk_curve_st = compute_aurc_exact(conf_st, corr_st)

    eq_cov_mlp = evaluate_at_equal_coverages(conf_mlp, corr_mlp, target_coverages)
    eq_cov_st = evaluate_at_equal_coverages(conf_st, corr_mlp * 0 + corr_st, target_coverages)

    fixed_taus = [0.0, 0.60, 0.70, 0.80, 0.90, 0.95]
    fixed_tau_mlp = evaluate_at_fixed_thresholds(conf_mlp, corr_mlp, fixed_taus)
    fixed_tau_st = evaluate_at_fixed_thresholds(conf_st, corr_st, fixed_taus)

    # 2. ECE (15 bins) & Brier Score
    ece_mlp = compute_ece_and_bins(conf_mlp, corr_mlp, n_bins=15)
    ece_st = compute_ece_and_bins(conf_st, corr_st, n_bins=15)

    brier_mlp_full, nll_mlp_full = compute_brier_and_nll(probs_mlp_raw, y_true_idx_mlp)
    brier_mlp_28_renorm, nll_mlp_28_renorm = compute_brier_and_nll(probs_mlp_28_renorm, y_true_idx28)
    brier_st_29, nll_st_29 = compute_brier_and_nll(probs_st_29, y_true_idx29)
    brier_st_28_renorm, nll_st_28_renorm = compute_brier_and_nll(probs_st_28_renorm, y_true_idx28)

    # 3. Export 300 DPI plots
    rc_paths = [
        OUTPUT_DIR / "fig_risk_coverage_equal_cov.png",
        STATICSL_DIR / "plots" / "phase2" / "fig_risk_coverage_equal_cov.png",
    ]
    ece_paths = [
        OUTPUT_DIR / "fig_reliability_diagram_ece.png",
        STATICSL_DIR / "plots" / "phase2" / "fig_reliability_diagram_ece.png",
    ]
    plot_risk_coverage(
        cov_curve_mlp, risk_curve_mlp, aurc_mlp, eq_cov_mlp,
        cov_curve_st, risk_curve_st, aurc_st, eq_cov_st,
        rc_paths,
    )
    plot_reliability_diagram(
        ece_mlp, brier_mlp_full,
        ece_st, brier_st_29,
        ece_paths,
    )

    out_metrics = {
        "task": "1.2_risk_coverage_and_calibration",
        "n_samples": 12211,
        "aurc": {
            "mlp_bafc4548": aurc_mlp,
            "mlp_aurc_x1e3": round(aurc_mlp * 1000.0, 4),
            "st_hybrid_66fef8ef": aurc_st,
            "st_hybrid_aurc_x1e3": round(aurc_st * 1000.0, 4),
        },
        "calibration": {
            "mlp_bafc4548": {
                **ece_mlp,
                "brier_score_native": round(brier_mlp_full, 6),
                "brier_score_28class_renorm": round(brier_mlp_28_renorm, 6),
                "nll_native": round(nll_mlp_full, 6),
                "nll_28class_renorm": round(nll_mlp_28_renorm, 6),
            },
            "st_hybrid_66fef8ef": {
                **ece_st,
                "brier_score_native": round(brier_st_29, 6),
                "brier_score_28class_renorm": round(brier_st_28_renorm, 6),
                "nll_native": round(nll_st_29, 6),
                "nll_28class_renorm": round(nll_st_28_renorm, 6),
            },
        },
        "equal_coverage_table_4_9": {
            "target_coverages_pct": target_coverages,
            "mlp_bafc4548": eq_cov_mlp,
            "st_hybrid_66fef8ef": eq_cov_st,
        },
        "fixed_threshold_comparison_reference": {
            "thresholds_tau": fixed_taus,
            "mlp_bafc4548": fixed_tau_mlp,
            "st_hybrid_66fef8ef": fixed_tau_st,
        },
        "figures_300dpi": {
            "risk_coverage_equal_cov": str(rc_paths[0]),
            "reliability_diagram_ece": str(ece_paths[0]),
        },
    }

    for p in (
        OUTPUT_DIR / "risk_coverage_ece_metrics.json",
        STATICSL_DIR / "reports" / "phase2" / "risk_coverage_ece_metrics.json",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out_metrics, f, indent=2, ensure_ascii=False)

    print(f"[✓] MLP      : AURC = {aurc_mlp*1000:.4f}e-3 | ECE(15) = {ece_mlp['ece_pct']:.2f}% | Brier = {brier_mlp_full:.4f}")
    print(f"[✓] ST-Hybrid: AURC = {aurc_st*1000:.4f}e-3 | ECE(15) = {ece_st['ece_pct']:.2f}% | Brier = {brier_st_29:.4f}")
    print("\n--- EQUAL COVERAGE COMPARISON ---")
    for rm, rs in zip(eq_cov_mlp, eq_cov_st):
        c = rm["target_coverage_pct"]
        print(
            f"  Cov {c:5.1f}%: MLP Acc={rm['accepted_accuracy_pct']:6.2f}% ({rm['accepted_errors']:3d} err, tau={rm['effective_threshold_tau']:.4f}) | "
            f"ST Acc={rs['accepted_accuracy_pct']:6.2f}% ({rs['accepted_errors']:3d} err, tau={rs['effective_threshold_tau']:.4f})"
        )
    print(f"[✓] Saved 300 DPI plots: {rc_paths[0]} & {ece_paths[0]}")
    return out_metrics


if __name__ == "__main__":
    run_task_1_2()
