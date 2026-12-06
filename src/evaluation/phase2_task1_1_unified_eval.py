#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 1.1 — Lock single MLP checkpoint (bafc4548) & Unified Landmark Evaluation on 12,211 samples
================================================================================================
- Locks single `model1_mlp_best.pth` (SHA256 prefix `bafc4548`) across `hand_gesture`, `staticsl`,
  and `staticsl_yolo`, backing up old `ea889c66` checkpoint.
- Restores full 18,323-row `val.csv` if truncated and synchronizes canonical 5/3/2 Hybrid manifests.
- Evaluates BOTH LandmarkMLP (`bafc4548`) and Optimized ST-Hybrid (`66fef8ef`) on the EXACT same
  12,211 test samples belonging to the 28 hand classes (`A-Z`, `del`, `space`), preserving row order.
- Computes:
  1. Overall Accuracy, Macro Precision/Recall/F1, Weighted F1, Wilson 95% CI on 12,211 samples
     (plus Mirrored left-hand simulation & Combined 24,422 two-hand metrics).
  2. Breakdown across ASL_Raw (11,843) and 5 webcam members (368 total: Bao, Dat, Khai, Tien, Viet)
     for BOTH MLP and ST-Hybrid (original, mirrored, combined).
  3. Per-class Precision, Recall, F1, Support across all 28 hand classes on 12,211 samples for BOTH models.
  4. Paired 2x2 McNemar contingency table (`n_11`, `n_10`, `n_01`, `n_00`) + `statsmodels` McNemar test
     (`exact=False, correction=True` chi2 & p-value, plus `exact=True` binomial p-value).
- Saves:
  - `unified_landmark_eval.json`
  - `unified_landmark_predictions_12211.csv`
  - `unified_landmark_probs_12211.npz`
"""

import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import numpy as np
import pandas as pd
import torch
import keras
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from statsmodels.stats.contingency_tables import mcnemar

# Setup paths (auto-resolves on Mac, Linux, and Google Colab; overridable via PHASE2_ROOT)
PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
HAND_GESTURE_DIR = PHASE2_ROOT / "hand_gesture"
STATICSL_YOLO_DIR = PHASE2_ROOT / "staticsl_yolo"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

if str(STATICSL_DIR) not in sys.path:
    sys.path.insert(0, str(STATICSL_DIR))

from src.models.st_hybrid import load_st_hybrid_compat  # registers custom Keras layers (`slr_models`)
from src.preprocessing.normalization import normalize_12_9

ASL_CLASSES_29 = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "nothing", "space"]
HAND_CLASSES_28 = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "space"]
FEATURE_COLS = [f"r{i}" for i in range(63)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci_95(correct: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p)) / total + (z * z) / (4.0 * total * total))
    return (max(0.0, center - half), min(1.0, center + half))


class LandmarkMLP(torch.nn.Module):
    """Exact LandmarkMLP architecture from hand_gesture/src/models/model1_mlp/model.py."""

    def __init__(self, in_dim=63, hidden=(128, 64, 32), num_classes=28, dropout=0.3):
        super().__init__()
        layers_list, prev = [], in_dim
        for h in hidden:
            layers_list += [
                torch.nn.Linear(prev, h),
                torch.nn.BatchNorm1d(h),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
            ]
            prev = h
        layers_list.append(torch.nn.Linear(prev, num_classes))
        self.net = torch.nn.Sequential(*layers_list)

    def forward(self, x):
        return self.net(x)


def load_mlp_checkpoint(ckpt_path: Path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = LandmarkMLP(cfg["in_dim"], tuple(cfg["hidden"]), cfg["num_classes"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def normalize_mlp_max_abs(raw_63: np.ndarray) -> np.ndarray:
    """Exact geometric normalization from hand_gesture/src/preprocessing/normalize_landmarks.py."""
    X = np.asarray(raw_63, dtype=np.float32).reshape(-1, 21, 3)
    X = X - X[:, 0:1, :]
    scale = np.max(np.abs(X), axis=(1, 2), keepdims=True)
    scale[scale < 1e-6] = 1.0
    return (X / scale).reshape(-1, 63)


def mirror_flat_63(X_63: np.ndarray) -> np.ndarray:
    out = X_63.copy()
    out[:, 0::3] = -out[:, 0::3]
    return out


def predict_mlp_probs(model: LandmarkMLP, X_norm_63: np.ndarray, mean: np.ndarray, scale: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    X_scaled = ((X_norm_63 - mean) / scale).astype(np.float32)
    probs_list = []
    with torch.no_grad():
        for i in range(0, len(X_scaled), batch_size):
            batch = torch.from_numpy(X_scaled[i : i + batch_size])
            logits = model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs)
    return np.vstack(probs_list)


def sync_checkpoints_and_manifests() -> Dict[str, str]:
    src_mlp = HAND_GESTURE_DIR / "checkpoints" / "model1_mlp_best.pth"
    src_sha = sha256_file(src_mlp)
    assert src_sha.startswith("bafc4548"), f"Expected bafc4548 MLP checkpoint, got {src_sha}"

    dst_staticsl = STATICSL_DIR / "checkpoints" / "model1_mlp_best.pth"
    old_backup = STATICSL_DIR / "checkpoints" / "model1_mlp_best_old_ea889c66.pth"
    old_sha = None
    if dst_staticsl.exists():
        cur_sha = sha256_file(dst_staticsl)
        if cur_sha != src_sha:
            old_sha = cur_sha
            if not old_backup.exists():
                shutil.copy2(dst_staticsl, old_backup)
            shutil.copy2(src_mlp, dst_staticsl)
    else:
        shutil.copy2(src_mlp, dst_staticsl)
    if old_backup.exists() and old_sha is None:
        old_sha = sha256_file(old_backup)

    dst_yolo = STATICSL_YOLO_DIR / "checkpoints" / "model1_mlp_best.pth"
    if dst_yolo.parent.exists():
        shutil.copy2(src_mlp, dst_yolo)

    # Restore full 18,323-row val.csv in staticsl if needed
    val_csv = STATICSL_DIR / "data" / "hybrid_manifest" / "val.csv"
    val_bak = STATICSL_DIR / "data" / "hybrid_manifest" / "val_backup_70_15_15.csv"
    if val_csv.exists() and val_bak.exists():
        df_val = pd.read_csv(val_csv)
        df_val_bak = pd.read_csv(val_bak)
        if len(df_val) < len(df_val_bak) and len(df_val_bak) == 18323:
            shutil.copy2(val_csv, STATICSL_DIR / "data" / "hybrid_manifest" / "val_truncated_5250_bak.csv")
            shutil.copy2(val_bak, val_csv)

    # Sync canonical staticsl manifests to hand_gesture so both repos evaluate identical splits
    for split_name in ["train.csv", "val.csv", "test.csv"]:
        s_path = STATICSL_DIR / "data" / "hybrid_manifest" / split_name
        h_path = HAND_GESTURE_DIR / "data" / "hybrid_manifest" / split_name
        if s_path.exists() and h_path.exists():
            if sha256_file(s_path) != sha256_file(h_path):
                bak_h = HAND_GESTURE_DIR / "data" / "hybrid_manifest" / f"{split_name}.pre_sync_bak"
                if not bak_h.exists():
                    shutil.copy2(h_path, bak_h)
                shutil.copy2(s_path, h_path)

    st_ckpt = STATICSL_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"
    return {
        "locked_mlp_checkpoint_path": str(dst_staticsl),
        "locked_mlp_sha256": sha256_file(dst_staticsl),
        "hand_gesture_mlp_sha256": sha256_file(src_mlp),
        "archived_old_staticsl_mlp_sha256": old_sha,
        "st_hybrid_checkpoint_path": str(st_ckpt),
        "st_hybrid_sha256": sha256_file(st_ckpt),
        "test_manifest_sha256": sha256_file(STATICSL_DIR / "data" / "hybrid_manifest" / "test.csv"),
    }


def compute_summary_metrics(y_true_str: np.ndarray, y_pred_str: np.ndarray, classes_28: List[str]) -> Dict:
    n = len(y_true_str)
    correct = int(np.sum(y_true_str == y_pred_str))
    errors = int(n - correct)
    acc = correct / n if n > 0 else 0.0
    ci_low, ci_high = wilson_ci_95(correct, n)
    macro_p = float(precision_score(y_true_str, y_pred_str, labels=classes_28, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true_str, y_pred_str, labels=classes_28, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true_str, y_pred_str, labels=classes_28, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_str, y_pred_str, labels=classes_28, average="weighted", zero_division=0))
    return {
        "n_samples": int(n),
        "correct": correct,
        "errors": errors,
        "accuracy": float(acc),
        "accuracy_pct": round(acc * 100.0, 4),
        "wilson_95_ci": [float(ci_low), float(ci_high)],
        "wilson_95_ci_pct": [round(ci_low * 100.0, 4), round(ci_high * 100.0, 4)],
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "macro_f1_pct": round(macro_f1 * 100.0, 4),
        "weighted_f1": weighted_f1,
        "weighted_f1_pct": round(weighted_f1 * 100.0, 4),
    }


def compute_per_class_table(y_true_str: np.ndarray, y_pred_str: np.ndarray, classes_28: List[str]) -> Dict[str, Dict]:
    rep = classification_report(
        y_true_str,
        y_pred_str,
        labels=classes_28,
        target_names=classes_28,
        output_dict=True,
        zero_division=0,
    )
    out = {}
    for cls in classes_28:
        d = rep[cls]
        out[cls] = {
            "precision": float(d["precision"]),
            "recall": float(d["recall"]),
            "f1_score": float(d["f1-score"]),
            "precision_pct": round(float(d["precision"]) * 100.0, 2),
            "recall_pct": round(float(d["recall"]) * 100.0, 2),
            "f1_pct": round(float(d["f1-score"]) * 100.0, 2),
            "support": int(d["support"]),
        }
    return out


def top_confused_pairs(y_true_str: np.ndarray, y_pred_str: np.ndarray, classes_28: List[str], top_k: int = 15) -> List[Dict]:
    cm = confusion_matrix(y_true_str, y_pred_str, labels=classes_28)
    pairs = []
    for r_idx, t_cls in enumerate(classes_28):
        row_sum = int(np.sum(cm[r_idx, :]))
        for c_idx, p_cls in enumerate(classes_28):
            if r_idx != c_idx and cm[r_idx, c_idx] > 0:
                cnt = int(cm[r_idx, c_idx])
                pairs.append({
                    "true_class": t_cls,
                    "pred_class": p_cls,
                    "count": cnt,
                    "true_support": row_sum,
                    "row_error_pct": round(cnt / max(1, row_sum) * 100.0, 3),
                })
    pairs.sort(key=lambda x: (-x["count"], x["true_class"], x["pred_class"]))
    return pairs[:top_k]


def run_unified_evaluation() -> Dict:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (STATICSL_DIR / "reports" / "phase2").mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("TASK 1.1: LOCK CHECKPOINT & UNIFIED 12,211 LANDMARK EVALUATION")
    print("=" * 72)

    sync_info = sync_checkpoints_and_manifests()
    print(f"[✓] Locked MLP SHA256:       {sync_info['locked_mlp_sha256']}")
    print(f"[✓] Archived old MLP SHA256: {sync_info['archived_old_staticsl_mlp_sha256']}")
    print(f"[✓] ST-Hybrid SHA256:        {sync_info['st_hybrid_sha256']}")

    # 1. Load canonical test.csv and filter 6 'nothing' rows -> exact 12,211 samples
    test_csv_path = STATICSL_DIR / "data" / "hybrid_manifest" / "test.csv"
    df_full = pd.read_csv(test_csv_path)
    n_full = len(df_full)
    nothing_mask = df_full["label"] == "nothing"
    n_nothing = int(nothing_mask.sum())

    df = df_full[~nothing_mask].copy().reset_index(drop=False).rename(columns={"index": "orig_test_row_idx"})
    df["sample_id"] = np.arange(len(df), dtype=int)
    df["member_clean"] = df["member"].fillna("ASL_Raw").astype(str)

    assert len(df) == 12211, f"Expected 12,211 samples, got {len(df)}"
    assert set(df["label"].unique()) == set(HAND_CLASSES_28), "Unexpected classes in filtered 12,211 test set"
    print(f"[✓] Filtered test.csv: {n_full:,} total - {n_nothing} 'nothing' = {len(df):,} samples (28 hand classes)")

    raw_63 = df[FEATURE_COLS].values.astype(np.float32)
    y_true_str = df["label"].values.astype(str)
    y_true_idx28 = np.array([HAND_CLASSES_28.index(lbl) for lbl in y_true_str], dtype=np.int64)

    # 2. Evaluate Model 1: LandmarkMLP (bafc4548 — 29 classes trained on Hybrid manifest)
    mlp_model, mlp_ckpt = load_mlp_checkpoint(Path(sync_info["locked_mlp_checkpoint_path"]))
    mlp_classes = list(mlp_ckpt["classes"])
    assert set(HAND_CLASSES_28).issubset(set(mlp_classes)), f"Missing hand classes in MLP: {mlp_classes}"
    mlp_mean = np.array(mlp_ckpt["scaler_mean"], dtype=np.float32)
    mlp_scale = np.array(mlp_ckpt["scaler_scale"], dtype=np.float32)

    X_mlp_orig = normalize_mlp_max_abs(raw_63)
    X_mlp_mirr = mirror_flat_63(X_mlp_orig)

    probs_mlp_orig = predict_mlp_probs(mlp_model, X_mlp_orig, mlp_mean, mlp_scale)
    probs_mlp_mirr = predict_mlp_probs(mlp_model, X_mlp_mirr, mlp_mean, mlp_scale)

    pred_mlp_idx_orig = np.argmax(probs_mlp_orig, axis=1)
    pred_mlp_str_orig = np.array([mlp_classes[i] for i in pred_mlp_idx_orig], dtype=object)
    conf_mlp_orig = np.max(probs_mlp_orig, axis=1)
    n_mlp_pred_nothing_orig = int(np.sum(pred_mlp_str_orig == "nothing"))

    pred_mlp_idx_mirr = np.argmax(probs_mlp_mirr, axis=1)
    pred_mlp_str_mirr = np.array([mlp_classes[i] for i in pred_mlp_idx_mirr], dtype=object)
    n_mlp_pred_nothing_mirr = int(np.sum(pred_mlp_str_mirr == "nothing"))

    hand28_in_mlp = [mlp_classes.index(c) for c in HAND_CLASSES_28]
    probs_mlp_28_slice_orig = probs_mlp_orig[:, hand28_in_mlp]
    probs_mlp_28_renorm_orig = probs_mlp_28_slice_orig / np.clip(
        np.sum(probs_mlp_28_slice_orig, axis=1, keepdims=True), 1e-12, None
    )

    # Also evaluate locked MLP on full 12,217 rows (if 29 classes)
    acc_mlp_full_12217 = None
    if len(mlp_classes) == 29:
        X_mlp_full_12217 = normalize_mlp_max_abs(df_full[FEATURE_COLS].values.astype(np.float32))
        probs_mlp_full_12217 = predict_mlp_probs(mlp_model, X_mlp_full_12217, mlp_mean, mlp_scale)
        pred_mlp_full_12217 = np.array([mlp_classes[i] for i in np.argmax(probs_mlp_full_12217, axis=1)], dtype=object)
        acc_mlp_full_12217 = float(accuracy_score(df_full["label"].values.astype(str), pred_mlp_full_12217))

    # Also evaluate archived MLP checkpoints (ea889c66 in staticsl & 95f0259a in hand_gesture/sign-language-recognition-colab)
    old_mlp_summary = None
    old_mlp_path = STATICSL_DIR / "checkpoints" / "model1_mlp_best_old_ea889c66.pth"
    if old_mlp_path.exists():
        old_m, old_c = load_mlp_checkpoint(old_mlp_path)
        old_probs = predict_mlp_probs(
            old_m,
            X_mlp_orig,
            np.array(old_c["scaler_mean"], dtype=np.float32),
            np.array(old_c["scaler_scale"], dtype=np.float32),
        )
        old_pred_str = np.array([old_c["classes"][i] for i in np.argmax(old_probs, axis=1)], dtype=object)
        old_mlp_summary = compute_summary_metrics(y_true_str, old_pred_str, HAND_CLASSES_28)
        old_mlp_summary["sha256"] = sha256_file(old_mlp_path)

    colab_sub_mlp_summary = None
    colab_sub_path = HAND_GESTURE_DIR / "sign-language-recognition-colab" / "checkpoints" / "model1_mlp_best.pth"
    if colab_sub_path.exists():
        sub_m, sub_c = load_mlp_checkpoint(colab_sub_path)
        sub_probs = predict_mlp_probs(
            sub_m,
            X_mlp_orig,
            np.array(sub_c["scaler_mean"], dtype=np.float32),
            np.array(sub_c["scaler_scale"], dtype=np.float32),
        )
        sub_pred_str = np.array([sub_c["classes"][i] for i in np.argmax(sub_probs, axis=1)], dtype=object)
        colab_sub_mlp_summary = compute_summary_metrics(y_true_str, sub_pred_str, HAND_CLASSES_28)
        colab_sub_mlp_summary["sha256"] = sha256_file(colab_sub_path)

    # 3. Evaluate Model 2: Optimized ST-Hybrid (66fef8ef)
    st_model = load_st_hybrid_compat(sync_info["st_hybrid_checkpoint_path"], num_classes=29)
    raw_21_3 = raw_63.reshape(-1, 21, 3)
    X_st_orig = np.stack([normalize_12_9(lm) for lm in raw_21_3], axis=0).astype(np.float32)
    X_st_mirr = X_st_orig.copy()
    X_st_mirr[:, :, 0] = -X_st_mirr[:, :, 0]

    probs_st_29_orig = st_model.predict(X_st_orig, batch_size=256, verbose=0)
    probs_st_29_mirr = st_model.predict(X_st_mirr, batch_size=256, verbose=0)

    pred_st_29_idx_orig = np.argmax(probs_st_29_orig, axis=1)
    pred_st_str_orig = np.array([ASL_CLASSES_29[i] for i in pred_st_29_idx_orig], dtype=object)
    conf_st_orig = np.max(probs_st_29_orig, axis=1)
    n_st_pred_nothing_orig = int(np.sum(pred_st_str_orig == "nothing"))

    pred_st_29_idx_mirr = np.argmax(probs_st_29_mirr, axis=1)
    pred_st_str_mirr = np.array([ASL_CLASSES_29[i] for i in pred_st_29_idx_mirr], dtype=object)
    n_st_pred_nothing_mirr = int(np.sum(pred_st_str_mirr == "nothing"))

    # Extract 28-class probability slice for ST-Hybrid (for Brier/ECE; also keep full 29-class max_prob)
    hand28_in_29 = [ASL_CLASSES_29.index(c) for c in HAND_CLASSES_28]
    probs_st_28_slice_orig = probs_st_29_orig[:, hand28_in_29]
    probs_st_28_renorm_orig = probs_st_28_slice_orig / np.clip(
        np.sum(probs_st_28_slice_orig, axis=1, keepdims=True), 1e-12, None
    )

    # Also evaluate ST-Hybrid on all 12,217 rows (including 6 'nothing') for full transparency in Table 4.2
    raw_full_21_3 = df_full[FEATURE_COLS].values.astype(np.float32).reshape(-1, 21, 3)
    X_st_full_12217 = np.stack([normalize_12_9(lm) for lm in raw_full_21_3], axis=0).astype(np.float32)
    probs_st_full_12217 = st_model.predict(X_st_full_12217, batch_size=256, verbose=0)
    pred_st_full_12217 = np.array([ASL_CLASSES_29[i] for i in np.argmax(probs_st_full_12217, axis=1)], dtype=object)
    acc_st_full_12217 = float(accuracy_score(df_full["label"].values.astype(str), pred_st_full_12217))

    # 4. Compute Summary Metrics (Original 12,211, Mirrored 12,211, Combined 24,422)
    mlp_orig_metrics = compute_summary_metrics(y_true_str, pred_mlp_str_orig, HAND_CLASSES_28)
    mlp_orig_metrics["num_output_classes_in_ckpt"] = len(mlp_classes)
    mlp_orig_metrics["predicted_nothing_on_hand_samples"] = n_mlp_pred_nothing_orig
    if acc_mlp_full_12217 is not None:
        mlp_orig_metrics["full_12217_29class_accuracy_pct"] = round(acc_mlp_full_12217 * 100.0, 4)
    mlp_mirr_metrics = compute_summary_metrics(y_true_str, pred_mlp_str_mirr, HAND_CLASSES_28)
    mlp_mirr_metrics["predicted_nothing_on_hand_samples"] = n_mlp_pred_nothing_mirr
    mlp_comb_metrics = compute_summary_metrics(
        np.concatenate([y_true_str, y_true_str]),
        np.concatenate([pred_mlp_str_orig, pred_mlp_str_mirr]),
        HAND_CLASSES_28,
    )

    st_orig_metrics = compute_summary_metrics(y_true_str, pred_st_str_orig, HAND_CLASSES_28)
    st_orig_metrics["predicted_nothing_on_hand_samples"] = n_st_pred_nothing_orig
    st_orig_metrics["full_12217_29class_accuracy_pct"] = round(acc_st_full_12217 * 100.0, 4)

    st_mirr_metrics = compute_summary_metrics(y_true_str, pred_st_str_mirr, HAND_CLASSES_28)
    st_mirr_metrics["predicted_nothing_on_hand_samples"] = n_st_pred_nothing_mirr
    st_comb_metrics = compute_summary_metrics(
        np.concatenate([y_true_str, y_true_str]),
        np.concatenate([pred_st_str_orig, pred_st_str_mirr]),
        HAND_CLASSES_28,
    )

    # 5. Breakdown across ASL_Raw (11,843) & 5 Webcam Members (368 total) for BOTH models (Table 4.5)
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
    member_breakdown = {}
    for key in member_order:
        if key == "ASL_Raw":
            mask = (df["member_clean"] == "ASL_Raw").values
        elif key == "Webcam_Total":
            mask = (df["member_clean"] != "ASL_Raw").values
        else:
            mask = (df["member_clean"] == key).values

        yt_sub = y_true_str[mask]
        mlp_o_sub = pred_mlp_str_orig[mask]
        mlp_m_sub = pred_mlp_str_mirr[mask]
        st_o_sub = pred_st_str_orig[mask]
        st_m_sub = pred_st_str_mirr[mask]

        n_sub = int(np.sum(mask))
        mlp_o_corr = int(np.sum(yt_sub == mlp_o_sub))
        mlp_m_corr = int(np.sum(yt_sub == mlp_m_sub))
        st_o_corr = int(np.sum(yt_sub == st_o_sub))
        st_m_corr = int(np.sum(yt_sub == st_m_sub))

        # Paired McNemar on subgroup if discordant > 0
        sub_c_mlp = yt_sub == mlp_o_sub
        sub_c_st = yt_sub == st_o_sub
        sub_n11 = int(np.sum(sub_c_mlp & sub_c_st))
        sub_n10 = int(np.sum(sub_c_mlp & ~sub_c_st))
        sub_n01 = int(np.sum(~sub_c_mlp & sub_c_st))
        sub_n00 = int(np.sum(~sub_c_mlp & ~sub_c_st))
        sub_p_exact = float(mcnemar([[sub_n11, sub_n10], [sub_n01, sub_n00]], exact=True).pvalue) if (sub_n10 + sub_n01) > 0 else 1.0

        member_breakdown[key] = {
            "display_name": member_display_vi[key],
            "n_samples": n_sub,
            "mlp": {
                "orig_correct": mlp_o_corr,
                "orig_errors": n_sub - mlp_o_corr,
                "orig_acc_pct": round(mlp_o_corr / n_sub * 100.0, 2),
                "orig_wilson95_pct": [round(x * 100.0, 2) for x in wilson_ci_95(mlp_o_corr, n_sub)],
                "mirror_correct": mlp_m_corr,
                "mirror_acc_pct": round(mlp_m_corr / n_sub * 100.0, 2),
                "combined_2hand_acc_pct": round((mlp_o_corr + mlp_m_corr) / (2 * n_sub) * 100.0, 2),
                "macro_f1_pct": round(float(f1_score(yt_sub, mlp_o_sub, labels=HAND_CLASSES_28, average="macro", zero_division=0)) * 100.0, 2),
            },
            "st_hybrid": {
                "orig_correct": st_o_corr,
                "orig_errors": n_sub - st_o_corr,
                "orig_acc_pct": round(st_o_corr / n_sub * 100.0, 2),
                "orig_wilson95_pct": [round(x * 100.0, 2) for x in wilson_ci_95(st_o_corr, n_sub)],
                "mirror_correct": st_m_corr,
                "mirror_acc_pct": round(st_m_corr / n_sub * 100.0, 2),
                "combined_2hand_acc_pct": round((st_o_corr + st_m_corr) / (2 * n_sub) * 100.0, 2),
                "macro_f1_pct": round(float(f1_score(yt_sub, st_o_sub, labels=HAND_CLASSES_28, average="macro", zero_division=0)) * 100.0, 2),
            },
            "mcnemar_2x2": {
                "n_11": sub_n11,
                "n_10_mlp_only": sub_n10,
                "n_01_st_only": sub_n01,
                "n_00": sub_n00,
                "exact_pvalue": sub_p_exact,
            },
        }

    # 6. Per-class Precision/Recall/F1 on 12,211 Hybrid test samples (Table 4.6)
    per_class_mlp_orig = compute_per_class_table(y_true_str, pred_mlp_str_orig, HAND_CLASSES_28)
    per_class_mlp_2hand = compute_per_class_table(
        np.concatenate([y_true_str, y_true_str]),
        np.concatenate([pred_mlp_str_orig, pred_mlp_str_mirr]),
        HAND_CLASSES_28,
    )
    per_class_st_orig = compute_per_class_table(y_true_str, pred_st_str_orig, HAND_CLASSES_28)
    per_class_st_2hand = compute_per_class_table(
        np.concatenate([y_true_str, y_true_str]),
        np.concatenate([pred_st_str_orig, pred_st_str_mirr]),
        HAND_CLASSES_28,
    )

    # Confusion matrices (28x28) on 12,211 samples
    cm_mlp_12211 = confusion_matrix(y_true_str, pred_mlp_str_orig, labels=HAND_CLASSES_28)
    cm_st_12211 = confusion_matrix(y_true_str, pred_st_str_orig, labels=HAND_CLASSES_28)

    # 7. Paired 2x2 McNemar Test on exact 12,211 samples
    correct_mlp = y_true_str == pred_mlp_str_orig
    correct_st = y_true_str == pred_st_str_orig

    n_11 = int(np.sum(correct_mlp & correct_st))
    n_10 = int(np.sum(correct_mlp & ~correct_st))  # MLP right, ST-Hybrid wrong
    n_01 = int(np.sum(~correct_mlp & correct_st))  # MLP wrong, ST-Hybrid right
    n_00 = int(np.sum(~correct_mlp & ~correct_st))  # both wrong
    assert n_11 + n_10 + n_01 + n_00 == 12211

    table_2x2 = [[n_11, n_10], [n_01, n_00]]
    res_chi2 = mcnemar(table_2x2, exact=False, correction=True)
    res_exact = mcnemar(table_2x2, exact=True)

    mcnemar_result = {
        "n_samples": 12211,
        "table_2x2": table_2x2,
        "n_11_both_correct": n_11,
        "n_10_mlp_correct_st_wrong": n_10,
        "n_01_mlp_wrong_st_correct": n_01,
        "n_00_both_wrong": n_00,
        "discordant_pairs_total": n_10 + n_01,
        "net_correct_diff_st_minus_mlp": n_01 - n_10,
        "chi2_continuity_corrected": float(res_chi2.statistic),
        "p_value_continuity_corrected": float(res_chi2.pvalue),
        "p_value_exact_binomial": float(res_exact.pvalue),
        "significant_at_alpha_0_05": bool(res_chi2.pvalue < 0.05),
    }

    # 8. Save aligned per-sample CSV and NPZ probability matrices
    pred_df = pd.DataFrame({
        "sample_id": df["sample_id"].values,
        "orig_test_row_idx": df["orig_test_row_idx"].values,
        "source_file": df["source_file"].values,
        "member": df["member_clean"].values,
        "y_true": y_true_str,
        "pred_mlp": pred_mlp_str_orig,
        "prob_mlp": np.round(conf_mlp_orig, 6),
        "pred_st": pred_st_str_orig,
        "prob_st": np.round(conf_st_orig, 6),
        "correct_mlp": correct_mlp.astype(int),
        "correct_st": correct_st.astype(int),
    })
    csv_out = OUTPUT_DIR / "unified_landmark_predictions_12211.csv"
    pred_df.to_csv(csv_out, index=False)

    npz_out = OUTPUT_DIR / "unified_landmark_probs_12211.npz"
    np.savez_compressed(
        npz_out,
        classes_28=np.array(HAND_CLASSES_28),
        classes_29=np.array(ASL_CLASSES_29),
        mlp_classes=np.array(mlp_classes),
        y_true_str=y_true_str,
        y_true_idx28=y_true_idx28,
        member=df["member_clean"].values.astype(str),
        source_file=df["source_file"].values.astype(str),
        probs_mlp_raw=probs_mlp_orig.astype(np.float32),
        probs_mlp_28_slice=probs_mlp_28_slice_orig.astype(np.float32),
        probs_mlp_28_renorm=probs_mlp_28_renorm_orig.astype(np.float32),
        probs_st_29=probs_st_29_orig.astype(np.float32),
        probs_st_28_slice=probs_st_28_slice_orig.astype(np.float32),
        probs_st_28_renorm=probs_st_28_renorm_orig.astype(np.float32),
        cm_mlp_12211=cm_mlp_12211,
        cm_st_12211=cm_st_12211,
    )

    eval_json = {
        "task": "1.1_unified_landmark_evaluation",
        "dataset_scope": {
            "manifest_path": str(test_csv_path),
            "total_rows_in_test_csv": n_full,
            "excluded_nothing_rows": n_nothing,
            "evaluated_hand_samples": 12211,
            "num_hand_classes": 28,
            "hand_classes": HAND_CLASSES_28,
            "asl_raw_samples": int((df["member_clean"] == "ASL_Raw").sum()),
            "webcam_member_samples": int((df["member_clean"] != "ASL_Raw").sum()),
        },
        "checkpoints": sync_info,
        "overall_12211": {
            "mlp_locked_bafc4548": {
                "orig_right_hand": mlp_orig_metrics,
                "mirrored_left_hand": mlp_mirr_metrics,
                "combined_two_hands_24422": mlp_comb_metrics,
            },
            "st_hybrid_66fef8ef": {
                "orig_right_hand": st_orig_metrics,
                "mirrored_left_hand": st_mirr_metrics,
                "combined_two_hands_24422": st_comb_metrics,
            },
            "archived_old_mlp_ea889c66_reference": old_mlp_summary,
            "archived_colab_subdir_mlp_95f0259a_reference": colab_sub_mlp_summary,
        },
        "mcnemar_paired_12211": mcnemar_result,
        "member_breakdown_table_4_5": member_breakdown,
        "per_class_28_hybrid_12211_table_4_6": {
            "mlp_orig_12211": per_class_mlp_orig,
            "mlp_two_hand_24422": per_class_mlp_2hand,
            "st_hybrid_orig_12211": per_class_st_orig,
            "st_hybrid_two_hand_24422": per_class_st_2hand,
        },
        "confusion_matrices_12211": {
            "labels": HAND_CLASSES_28,
            "mlp_counts": cm_mlp_12211.tolist(),
            "st_hybrid_counts": cm_st_12211.tolist(),
            "mlp_top_confusions": top_confused_pairs(y_true_str, pred_mlp_str_orig, HAND_CLASSES_28),
            "st_hybrid_top_confusions": top_confused_pairs(y_true_str, pred_st_str_orig, HAND_CLASSES_28),
            "mn_pair": {
                "mlp_M_to_N": int(cm_mlp_12211[HAND_CLASSES_28.index("M"), HAND_CLASSES_28.index("N")]),
                "mlp_N_to_M": int(cm_mlp_12211[HAND_CLASSES_28.index("N"), HAND_CLASSES_28.index("M")]),
                "st_M_to_N": int(cm_st_12211[HAND_CLASSES_28.index("M"), HAND_CLASSES_28.index("N")]),
                "st_N_to_M": int(cm_st_12211[HAND_CLASSES_28.index("N"), HAND_CLASSES_28.index("M")]),
            },
        },
        "artifacts_generated": {
            "predictions_csv": str(csv_out),
            "probs_npz": str(npz_out),
        },
    }

    json_out_1 = OUTPUT_DIR / "unified_landmark_eval.json"
    json_out_2 = STATICSL_DIR / "reports" / "phase2" / "unified_landmark_eval.json"
    for p in (json_out_1, json_out_2):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(eval_json, f, indent=2, ensure_ascii=False)

    print("\n--- SUMMARY ON EXACT 12,211 HAND SAMPLES ---")
    print(
        f"  MLP (bafc4548):      Acc = {mlp_orig_metrics['accuracy_pct']:.2f}% "
        f"({mlp_orig_metrics['correct']}/12211, {mlp_orig_metrics['errors']} errors), "
        f"Macro F1 = {mlp_orig_metrics['macro_f1_pct']:.2f}%, "
        f"95% CI = {mlp_orig_metrics['wilson_95_ci_pct']}"
    )
    if old_mlp_summary:
        print(
            f"  [Ref old ea889c66]:  Acc = {old_mlp_summary['accuracy_pct']:.2f}% "
            f"({old_mlp_summary['correct']}/12211, {old_mlp_summary['errors']} errors)"
        )
    print(
        f"  ST-Hybrid (66fef8):  Acc = {st_orig_metrics['accuracy_pct']:.2f}% "
        f"({st_orig_metrics['correct']}/12211, {st_orig_metrics['errors']} errors), "
        f"Macro F1 = {st_orig_metrics['macro_f1_pct']:.2f}%, "
        f"95% CI = {st_orig_metrics['wilson_95_ci_pct']}"
    )
    print(
        f"  McNemar 2x2:         [[n11={n_11}, n10(MLP only)={n_10}], [n01(ST only)={n_01}, n00={n_00}]] "
        f"-> chi2={res_chi2.statistic:.4f}, p={res_chi2.pvalue:.6f} (exact p={res_exact.pvalue:.6f})"
    )
    print("\n--- 5 WEBCAM MEMBERS BREAKDOWN (368 SAMPLES) ---")
    for k in member_order:
        mb = member_breakdown[k]
        print(
            f"  {k:14s} (n={mb['n_samples']:5d}): "
            f"MLP={mb['mlp']['orig_acc_pct']:6.2f}% (2-hand {mb['mlp']['combined_2hand_acc_pct']:6.2f}%) | "
            f"ST-Hybrid={mb['st_hybrid']['orig_acc_pct']:6.2f}% (2-hand {mb['st_hybrid']['combined_2hand_acc_pct']:6.2f}%)"
        )
    print(f"\n[✓] Saved unified_landmark_eval.json -> {json_out_1}")
    return eval_json


if __name__ == "__main__":
    run_unified_evaluation()
