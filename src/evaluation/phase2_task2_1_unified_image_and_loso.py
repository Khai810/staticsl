#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2.1 — Unified 3-Model RGB Image Evaluation & 5-Fold Leave-One-Signer-Out (LOSO) Benchmark
==============================================================================================
Part A (`unified_3model_image_test.json`):
- Constructs a 100% leakage-free held-out RGB Image Test Set from:
  1. All 368 held-out webcam positive hand images in `test.csv` (`Bao, Dat, Khai, Tien, Viet`)
  2. Deterministic 20% stratified test slice (`seed=42`) of MediaPipe-missed webcam positive images
     so the RGB test set reflects the true natural MediaPipe failure rate (`NO_DETECTION` kept in denominator!)
  3. All 28 official unseen Kaggle `asl_alphabet_test/*_test.jpg` positive images
  4. Held-out `'nothing'` background RGB images (`nothing_test.jpg` + unseen webcam `nothing` frames)
- Evaluates ALL 3 pipelines on the exact same RGB images:
  - Branch 1: MediaPipe HandLandmarker + LandmarkMLP (`bafc4548`) -> MediaPipe miss counted as `NO_DETECTION`
  - Branch 2: MediaPipe HandLandmarker + ST-Hybrid (`66fef8ef`)   -> MediaPipe miss counted as `NO_DETECTION`
  - Branch 3: YOLOv11n (`--yolo_ckpt`, at both locked thresholds `conf=0.25` and `conf=0.05`)
- Computes Positive Accuracy, Macro F1, Coverage, MediaPipe Failure Rate, Background FPR, and
  Paired 2x2 McNemar tests across all 3 model pairs (on all 28 classes when YOLO has 28/29 classes,
  and on the exact common 24-static-class subset when using the local 24-class YOLO checkpoint).

Part B (`loso_5signer_landmark_eval.json`):
- Runs full 5-Fold Leave-One-Signer-Out (LOSO) Cross-Validation across all 5 webcam signers
  (`Bao`, `Dat`, `Khai`, `Tien`, `Viet`) for BOTH `LandmarkMLP` and `ST-Hybrid` (trained on
  `ASL_Raw + 4 signers`, tested on 100% of the held-out 5th unseen signer), reporting per-signer
  metrics and `Mean ± Std` across the 5 unseen signers.
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader, TensorDataset
from ultralytics import YOLO

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
HAND_GESTURE_DIR = PHASE2_ROOT / "hand_gesture"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

if str(STATICSL_DIR) not in sys.path:
    sys.path.insert(0, str(STATICSL_DIR))

from src.models.st_hybrid import load_st_hybrid_compat
from src.preprocessing.normalization import normalize_12_9
from src.evaluation.phase2_task1_1_unified_eval import (
    ASL_CLASSES_29,
    FEATURE_COLS,
    HAND_CLASSES_28,
    LandmarkMLP,
    load_mlp_checkpoint,
    mirror_flat_63,
    normalize_mlp_max_abs,
    wilson_ci_95,
)
from src.evaluation.phase2_task1_3_cpu_benchmark_and_app import STHybridTorchExact
from src.evaluation.phase2_task2_2_controlled_ablation import augment_batch_vectorized, normalize_12_9_batch


def build_heldout_rgb_test_set() -> List[Dict]:
    """Builds leakage-free RGB test image manifest (positive 28-class + background 'nothing')."""
    df_tr = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "train.csv")
    df_va = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "val.csv")
    df_te = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "test.csv")

    train_val_files = set(df_tr["source_file"].astype(str)).union(set(df_va["source_file"].astype(str)))
    test_files = set(df_te["source_file"].astype(str))
    all_manifest_files = train_val_files.union(test_files)

    cap_root = STATICSL_DIR / "data" / "raw" / "custom_captured"
    fname_to_path = {}
    missed_by_group = {}
    missed_nothing = []

    for m_dir in sorted(cap_root.glob("*_dataset")):
        member = m_dir.name.replace("_dataset", "")
        for l_dir in sorted(p for p in m_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            label = l_dir.name
            for img_p in sorted(l_dir.glob("*.jpg")):
                fname = img_p.name
                fname_to_path[fname] = (img_p, label, member)
                if fname not in all_manifest_files:
                    if label == "nothing":
                        missed_nothing.append((img_p, label, member, fname))
                    elif label in HAND_CLASSES_28:
                        missed_by_group.setdefault((member, label), []).append((img_p, label, member, fname))

    records = []

    # 1. All held-out webcam rows from test.csv (368 positive + 6 nothing = 374)
    df_te_cap = df_te[df_te["member"].notna()]
    for _, row in df_te_cap.iterrows():
        fn = str(row["source_file"])
        if fn in fname_to_path:
            img_p, lbl, mem = fname_to_path[fn]
            records.append({
                "image_path": str(img_p),
                "file_name": fn,
                "label": lbl,
                "source_group": f"webcam_{mem}",
                "member": mem,
                "is_background": lbl == "nothing",
                "origin_note": "heldout_test_csv",
            })

    # 2. Deterministic 20% test slice of MediaPipe-missed positive webcam images (preserves natural miss rate!)
    rng = np.random.default_rng(42)
    for (mem, lbl), items in sorted(missed_by_group.items()):
        # Take ~20% (probabilistic rounding with deterministic rng so overall fraction is exact 20%)
        for img_p, l_str, m_str, fn in items:
            assert fn not in train_val_files
            if rng.uniform(0.0, 1.0) < 0.20:
                records.append({
                    "image_path": str(img_p),
                    "file_name": fn,
                    "label": l_str,
                    "source_group": f"webcam_{m_str}",
                    "member": m_str,
                    "is_background": False,
                    "origin_note": "heldout_20pct_mp_missed_pool",
                })

    # 3. Up to 40 unseen 'nothing' background webcam frames (never in train/val)
    rng_bg = np.random.default_rng(42)
    if missed_nothing:
        idx_bg = rng_bg.choice(len(missed_nothing), size=min(40, len(missed_nothing)), replace=False)
        for i in sorted(idx_bg):
            img_p, l_str, m_str, fn = missed_nothing[i]
            assert fn not in train_val_files
            records.append({
                "image_path": str(img_p),
                "file_name": fn,
                "label": "nothing",
                "source_group": f"webcam_{m_str}",
                "member": m_str,
                "is_background": True,
                "origin_note": "heldout_webcam_background",
            })

    # 4. Official 29 unseen Kaggle asl_alphabet_test/*_test.jpg images (28 positive + 1 nothing_test.jpg)
    kaggle_test_dir = STATICSL_DIR / "data" / "raw" / "asl-alphabet" / "asl_alphabet_test"
    if kaggle_test_dir.exists():
        for img_p in sorted(kaggle_test_dir.rglob("*_test.jpg")):
            raw_lbl = img_p.name.replace("_test.jpg", "")
            lbl = "del" if raw_lbl.lower() == "del" else ("space" if raw_lbl.lower() == "space" else ("nothing" if raw_lbl.lower() == "nothing" else raw_lbl))
            if lbl in ASL_CLASSES_29:
                records.append({
                    "image_path": str(img_p),
                    "file_name": img_p.name,
                    "label": lbl,
                    "source_group": "asl_alphabet_test",
                    "member": "ASL_Test",
                    "is_background": lbl == "nothing",
                    "origin_note": "official_kaggle_test",
                })

    return records


def extract_mp_with_padding_rgb(landmarker, img_bgr: np.ndarray, pad: int = 50) -> Optional[np.ndarray]:
    """Same non-crop adaptive border padding used in `extract_captured_landmarks.py`."""
    h, w = img_bgr.shape[:2]

    def _detect(im):
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        return landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    res = _detect(img_bgr)
    if res.hand_landmarks:
        return np.array([[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]], dtype=np.float32)

    for cur_pad, mode in [(pad, cv2.BORDER_CONSTANT), (pad, cv2.BORDER_REPLICATE), (pad + 30, cv2.BORDER_REPLICATE)]:
        if mode == cv2.BORDER_CONSTANT:
            padded = cv2.copyMakeBorder(img_bgr, cur_pad, cur_pad, cur_pad, cur_pad, mode, value=[0, 0, 0])
        else:
            padded = cv2.copyMakeBorder(img_bgr, cur_pad, cur_pad, cur_pad, cur_pad, mode)
        res = _detect(padded)
        if res.hand_landmarks:
            hp, wp = padded.shape[:2]
            coords = np.array([[lm.x, lm.y, lm.z] for lm in res.hand_landmarks[0]], dtype=np.float32)
            coords[:, 0] = (coords[:, 0] * wp - cur_pad) / w
            coords[:, 1] = (coords[:, 1] * hp - cur_pad) / h
            coords[:, 2] = (coords[:, 2] * wp) / w
            return coords
    return None


def score_image_predictions(
    y_true: List[str],
    y_pred: List[str],
    supported_pos_classes: List[str],
) -> Dict:
    pos_mask = [yt in supported_pos_classes for yt in y_true]
    bg_mask = [yt == "nothing" for yt in y_true]

    yt_pos = np.array([yt for yt, m in zip(y_true, pos_mask) if m], dtype=object)
    yp_pos = np.array([yp for yp, m in zip(y_pred, pos_mask) if m], dtype=object)

    n_pos = len(yt_pos)
    n_nodet = int(np.sum((yp_pos == "NO_DETECTION") | (yp_pos == "nothing")))
    n_accepted = n_pos - n_nodet
    n_corr = int(np.sum(yt_pos == yp_pos))
    pos_acc = n_corr / max(1, n_pos)
    acc_ci = wilson_ci_95(n_corr, n_pos)
    accepted_acc = n_corr / max(1, n_accepted) if n_accepted > 0 else 0.0
    macro_f1 = float(f1_score(yt_pos, yp_pos, labels=supported_pos_classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt_pos, yp_pos, labels=supported_pos_classes, average="weighted", zero_division=0))

    yp_bg = np.array([yp for yp, m in zip(y_pred, bg_mask) if m], dtype=object)
    n_bg = len(yp_bg)
    bg_fp = int(np.sum(~np.isin(yp_bg, ["NO_DETECTION", "nothing"]))) if n_bg > 0 else 0

    return {
        "n_positive_images": n_pos,
        "positive_correct": n_corr,
        "positive_errors_total": n_pos - n_corr,
        "no_detection_count": n_nodet,
        "no_detection_rate_pct": round(n_nodet / max(1, n_pos) * 100.0, 2),
        "coverage_pct": round(n_accepted / max(1, n_pos) * 100.0, 2),
        "positive_accuracy_pct": round(pos_acc * 100.0, 2),
        "positive_wilson95_pct": [round(acc_ci[0] * 100.0, 2), round(acc_ci[1] * 100.0, 2)],
        "accepted_accuracy_pct": round(accepted_acc * 100.0, 2),
        "macro_f1_supported_pct": round(macro_f1 * 100.0, 2),
        "weighted_f1_supported_pct": round(weighted_f1 * 100.0, 2),
        "n_background_images": n_bg,
        "background_false_positives": bg_fp,
        "background_fpr_pct": round(bg_fp / max(1, n_bg) * 100.0, 2) if n_bg > 0 else 0.0,
        "background_correct_rejection_rate_pct": round((n_bg - bg_fp) / max(1, n_bg) * 100.0, 2) if n_bg > 0 else 100.0,
    }


def paired_mcnemar_dict(yt: np.ndarray, p1: np.ndarray, p2: np.ndarray, name1: str, name2: str) -> Dict:
    c1 = yt == p1
    c2 = yt == p2
    n11 = int(np.sum(c1 & c2))
    n10 = int(np.sum(c1 & ~c2))
    n01 = int(np.sum(~c1 & c2))
    n00 = int(np.sum(~c1 & ~c2))
    if (n10 + n01) > 0:
        r_chi = mcnemar([[n11, n10], [n01, n00]], exact=False, correction=True)
        r_ex = mcnemar([[n11, n10], [n01, n00]], exact=True)
        chi2_v, p_chi, p_ex = float(r_chi.statistic), float(r_chi.pvalue), float(r_ex.pvalue)
    else:
        chi2_v, p_chi, p_ex = 0.0, 1.0, 1.0
    return {
        "pair": f"{name1} vs {name2}",
        "n_samples": int(len(yt)),
        "n_11_both_correct": n11,
        "n_10_first_only": n10,
        "n_01_second_only": n01,
        "n_00_both_wrong": n00,
        "chi2_corrected": round(chi2_v, 4),
        "p_value_corrected": round(p_chi, 6),
        "p_value_exact": round(p_ex, 6),
    }


def run_part_a_unified_3model_image_eval(yolo_ckpt_path: Path) -> Dict:
    print("=" * 72)
    print("TASK 2.1 (PART A): UNIFIED 3-MODEL RGB IMAGE EVALUATION")
    print("=" * 72)

    records = build_heldout_rgb_test_set()
    print(f"[✓] Built leakage-free RGB Test Set: {len(records)} images ({sum(not r['is_background'] for r in records)} positive + {sum(r['is_background'] for r in records)} 'nothing' background)")

    # Initialize MediaPipe HandLandmarker (conf=0.2 for positive extraction parity; conf=0.5 check on bg)
    task_model_path = str(STATICSL_DIR / "src" / "models" / "hand_landmarker.task")
    mp_opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=task_model_path, delegate=mp.tasks.BaseOptions.Delegate.CPU),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.2,
        min_hand_presence_confidence=0.2,
    )
    landmarker = mp.tasks.vision.HandLandmarker.create_from_options(mp_opts)

    mlp_model, mlp_ckpt = load_mlp_checkpoint(STATICSL_DIR / "checkpoints" / "model1_mlp_best.pth")
    mlp_classes = list(mlp_ckpt["classes"])
    mlp_mean = np.array(mlp_ckpt["scaler_mean"], dtype=np.float32)
    mlp_scale = np.array(mlp_ckpt["scaler_scale"], dtype=np.float32)

    st_model = load_st_hybrid_compat(str(STATICSL_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"))

    yolo_model = YOLO(str(yolo_ckpt_path))
    yolo_names = yolo_model.names  # dict {idx: class_name}
    yolo_supported_pos = [c for c in HAND_CLASSES_28 if c in set(yolo_names.values())]

    y_true_all = []
    pred_mlp_all, pred_st_all, pred_yolo_025_all, pred_yolo_005_all = [], [], [], []

    for rec in records:
        img = cv2.imread(rec["image_path"])
        y_true_all.append(rec["label"])

        # Branch 1 & 2: MediaPipe -> MLP & ST-Hybrid
        # On background 'nothing' frames, use standard live webcam detection (no border padding hallucination)
        if rec["is_background"]:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            res_bg = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            pts = np.array([[lm.x, lm.y, lm.z] for lm in res_bg.hand_landmarks[0]], dtype=np.float32) if res_bg.hand_landmarks else None
        else:
            pts = extract_mp_with_padding_rgb(landmarker, img, pad=50)

        if pts is None:
            pred_mlp_all.append("NO_DETECTION")
            pred_st_all.append("NO_DETECTION")
        else:
            vec_m = ((normalize_mlp_max_abs(pts.reshape(1, 63)) - mlp_mean) / mlp_scale).astype(np.float32)
            with torch.no_grad():
                pm = torch.softmax(mlp_model(torch.from_numpy(vec_m)), dim=1)[0].numpy()
            pred_mlp_all.append(mlp_classes[int(np.argmax(pm))])

            x_st = normalize_12_9(pts)[None, ...]
            ps = st_model(x_st, training=False).numpy()[0]
            pred_st_all.append(ASL_CLASSES_29[int(np.argmax(ps))])

        # Branch 3: YOLOv11n at conf=0.05 (single pass, then filter >= 0.25 for fixed threshold!)
        y_res = yolo_model.predict(img, imgsz=320, conf=0.05, iou=0.7, device="cpu", verbose=False)[0]
        if y_res.boxes is not None and len(y_res.boxes) > 0:
            confs = y_res.boxes.conf.cpu().numpy()
            clss = y_res.boxes.cls.cpu().numpy().astype(int)
            best_i = int(np.argmax(confs))
            top_conf = float(confs[best_i])
            top_lbl = str(yolo_names[int(clss[best_i])])
            pred_yolo_005_all.append(top_lbl)
            pred_yolo_025_all.append(top_lbl if top_conf >= 0.25 else "NO_DETECTION")
        else:
            pred_yolo_005_all.append("NO_DETECTION")
            pred_yolo_025_all.append("NO_DETECTION")

    landmarker.close()

    # 1. Full 28-class RGB evaluation for MLP & ST-Hybrid (and YOLO if 28 classes supported)
    scope_28 = {
        "supported_classes_count": 28,
        "mlp_bafc4548": score_image_predictions(y_true_all, pred_mlp_all, HAND_CLASSES_28),
        "st_hybrid_66fef8ef": score_image_predictions(y_true_all, pred_st_all, HAND_CLASSES_28),
    }
    pos28_mask = np.array([yt in HAND_CLASSES_28 for yt in y_true_all])
    scope_28["mcnemar_mlp_vs_st_hybrid_28cls"] = paired_mcnemar_dict(
        np.array(y_true_all, dtype=object)[pos28_mask],
        np.array(pred_mlp_all, dtype=object)[pos28_mask],
        np.array(pred_st_all, dtype=object)[pos28_mask],
        "LandmarkMLP",
        "ST-Hybrid",
    )
    if len(yolo_supported_pos) == 28:
        scope_28["yolov11n_conf_025"] = score_image_predictions(y_true_all, pred_yolo_025_all, HAND_CLASSES_28)
        scope_28["yolov11n_conf_005"] = score_image_predictions(y_true_all, pred_yolo_005_all, HAND_CLASSES_28)

    # 2. Exact Common Supported Subset (24 static classes if local V1 ckpt, or 28 if Auto V2 ckpt)
    common_mask = np.array([yt in yolo_supported_pos for yt in y_true_all])
    yt_com = np.array(y_true_all, dtype=object)[common_mask]
    pm_com = np.array(pred_mlp_all, dtype=object)[common_mask]
    ps_com = np.array(pred_st_all, dtype=object)[common_mask]
    py25_com = np.array(pred_yolo_025_all, dtype=object)[common_mask]
    py05_com = np.array(pred_yolo_005_all, dtype=object)[common_mask]

    common_eval = {
        "common_supported_classes_count": len(yolo_supported_pos),
        "common_supported_classes": yolo_supported_pos,
        "note": (
            "All 3 models evaluated on the exact same RGB images with NO_DETECTION kept in the denominator."
            + (" Local YOLO checkpoint has 24 static classes (excluding J, Z, del, space); pass --yolo_ckpt auto_v2_best.pt on Colab for all 28 classes." if len(yolo_supported_pos) < 28 else "")
        ),
        "mlp_bafc4548": score_image_predictions(y_true_all, pred_mlp_all, yolo_supported_pos),
        "st_hybrid_66fef8ef": score_image_predictions(y_true_all, pred_st_all, yolo_supported_pos),
        "yolov11n_conf_025": score_image_predictions(y_true_all, pred_yolo_025_all, yolo_supported_pos),
        "yolov11n_conf_005": score_image_predictions(y_true_all, pred_yolo_005_all, yolo_supported_pos),
        "mcnemar_3pairs": [
            paired_mcnemar_dict(yt_com, pm_com, ps_com, "LandmarkMLP", "ST-Hybrid"),
            paired_mcnemar_dict(yt_com, pm_com, py25_com, "LandmarkMLP", "YOLOv11n(0.25)"),
            paired_mcnemar_dict(yt_com, ps_com, py25_com, "ST-Hybrid", "YOLOv11n(0.25)"),
        ],
    }

    # 3. Domain breakdown (Studio Kaggle Test vs Real 5-Member Webcam)
    kaggle_idx = [i for i, r in enumerate(records) if r["source_group"] == "asl_alphabet_test"]
    webcam_idx = [i for i, r in enumerate(records) if r["source_group"] != "asl_alphabet_test"]
    domain_breakdown = {}
    for dom_name, idxs in [("kaggle_asl_test", kaggle_idx), ("webcam_5_members", webcam_idx)]:
        if not idxs:
            continue
        yt_d = [y_true_all[i] for i in idxs]
        pm_d = [pred_mlp_all[i] for i in idxs]
        ps_d = [pred_st_all[i] for i in idxs]
        py25_d = [pred_yolo_025_all[i] for i in idxs]
        domain_breakdown[dom_name] = {
            "mlp_bafc4548_common": score_image_predictions(yt_d, pm_d, yolo_supported_pos),
            "st_hybrid_66fef8ef_common": score_image_predictions(yt_d, ps_d, yolo_supported_pos),
            "yolov11n_conf_025_common": score_image_predictions(yt_d, py25_d, yolo_supported_pos),
        }

    out = {
        "task": "2.1a_unified_3model_rgb_image_evaluation",
        "yolo_checkpoint_used": str(yolo_ckpt_path),
        "yolo_checkpoint_sha256": hashlib.sha256(yolo_ckpt_path.read_bytes()).hexdigest(),
        "total_rgb_images_evaluated": len(records),
        "full_28_hand_classes_plus_bg": scope_28,
        "common_3model_head_to_head": common_eval,
        "domain_breakdown_common_classes": domain_breakdown,
    }

    for p in (
        OUTPUT_DIR / "unified_3model_image_test.json",
        STATICSL_DIR / "reports" / "phase2" / "unified_3model_image_test.json",
    ):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"  [28-cls RGB] MLP Acc={scope_28['mlp_bafc4548']['positive_accuracy_pct']:.2f}% (miss={scope_28['mlp_bafc4548']['no_detection_rate_pct']:.2f}%) | ST-Hybrid Acc={scope_28['st_hybrid_66fef8ef']['positive_accuracy_pct']:.2f}% | BG FPR: MLP={scope_28['mlp_bafc4548']['background_fpr_pct']:.2f}%, ST={scope_28['st_hybrid_66fef8ef']['background_fpr_pct']:.2f}%")
    print(f"  [{len(yolo_supported_pos)}-cls Common RGB] MLP={common_eval['mlp_bafc4548']['positive_accuracy_pct']:.2f}% | ST-Hybrid={common_eval['st_hybrid_66fef8ef']['positive_accuracy_pct']:.2f}% | YOLO(0.25)={common_eval['yolov11n_conf_025']['positive_accuracy_pct']:.2f}% (BG FPR={common_eval['yolov11n_conf_025']['background_fpr_pct']:.2f}%)")
    return out


# ---------------------------------------------------------------------------
# Part B — 5-Fold Leave-One-Signer-Out (LOSO) Cross-Validation
# ---------------------------------------------------------------------------
class TorchSTHybridTrainable(nn.Module):
    """Trainable PyTorch replica of Optimized ST-Hybrid for fast MPS/CUDA 5-Fold LOSO."""

    def __init__(self, num_classes: int = 28, embed_dim: int = 128, dropout: float = 0.15):
        super().__init__()
        self.joint_proj = nn.Linear(3, embed_dim)
        self.joint_pos_emb = nn.Embedding(21, embed_dim)
        self.finger_topo_emb = nn.Embedding(6, embed_dim)
        self.register_buffer("joint_ids", torch.arange(21, dtype=torch.long))
        self.register_buffer(
            "finger_ids",
            torch.tensor([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5], dtype=torch.long),
        )
        self.local_conv1 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.ln_c1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.local_conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.ln_c2 = nn.LayerNorm(embed_dim, eps=1e-6)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=256,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.gate_dense = nn.Linear(embed_dim * 2, embed_dim)
        self.gate_proj = nn.Linear(embed_dim, embed_dim)
        self.gate_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.orient_proj = nn.Linear(3, 32)
        self.fc_rep = nn.Linear(embed_dim + 32, 128)
        self.ln_head = nn.LayerNorm(128, eps=1e-6)
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(128, num_classes)

    def forward(self, inputs):
        x = self.joint_proj(inputs) + self.joint_pos_emb(self.joint_ids) + self.finger_topo_emb(self.finger_ids)
        c1 = F.gelu(self.local_conv1(x.transpose(1, 2)).transpose(1, 2))
        c1 = self.ln_c1(c1 + x)
        c2 = F.gelu(self.local_conv2(c1.transpose(1, 2)).transpose(1, 2))
        local_vec = self.ln_c2(c2 + c1).mean(dim=1)
        global_vec = self.transformer(x).mean(dim=1)
        gate = torch.sigmoid(self.gate_dense(torch.cat([local_vec, global_vec], dim=-1)))
        fused = gate * local_vec + (1.0 - gate) * global_vec
        fused_out = self.gate_norm(F.gelu(self.gate_proj(fused)) + fused)
        orient_feat = F.gelu(self.orient_proj(inputs[:, 9, :] - inputs[:, 0, :]))
        h = self.drop(self.ln_head(F.gelu(self.fc_rep(torch.cat([fused_out, orient_feat], dim=-1)))))
        return self.cls_head(h)


def run_part_b_loso_5signers(st_epochs: int = 12, mlp_epochs: int = 25) -> Dict:
    print("\n" + "=" * 72)
    print("TASK 2.1 (PART B): 5-FOLD LEAVE-ONE-SIGNER-OUT (LOSO) UNSEEN SIGNER EVAL")
    print("=" * 72)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    print(f"[*] LOSO Training Device: {device}")

    df_tr_raw = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "train.csv")
    df_va_raw = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "val.csv")
    df_te_raw = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "test.csv")

    # Canonical ASL_Raw training pool (29,605 rows from train.csv) + ALL 5-signer webcam rows (1,861 hand rows)
    df_asl_tr = df_tr_raw[(df_tr_raw["member"].isna()) & (df_tr_raw["label"] != "nothing")].copy()
    df_asl_tr["member_clean"] = "ASL_Raw"

    df_webcam_all = pd.concat(
        [
            df_tr_raw[df_tr_raw["member"].notna()],
            df_va_raw[df_va_raw["member"].notna()],
            df_te_raw[df_te_raw["member"].notna()],
        ],
        ignore_index=True,
    )
    df_webcam_all = df_webcam_all[df_webcam_all["label"] != "nothing"].copy()
    df_webcam_all["member_clean"] = df_webcam_all["member"].astype(str)

    df_28 = pd.concat([df_asl_tr, df_webcam_all], ignore_index=True).reset_index(drop=True)

    cls_to_id = {c: i for i, c in enumerate(HAND_CLASSES_28)}
    raw_all = df_28[FEATURE_COLS].values.astype(np.float32)
    y_all = np.array([cls_to_id[l] for l in df_28["label"].values], dtype=np.int64)
    members_all = df_28["member_clean"].values

    X_mlp_all = normalize_mlp_max_abs(raw_all)
    X_st_all = normalize_12_9_batch(raw_all)

    signers = ["Bao", "Dat", "Khai", "Tien", "Viet"]
    fold_results = []

    for held_out in signers:
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)

        test_mask = members_all == held_out
        pool_mask = ~test_mask

        # Verify ZERO leakage of held_out signer
        assert np.sum(members_all[pool_mask] == held_out) == 0

        idx_pool = np.where(pool_mask)[0]
        idx_tr, idx_va = train_test_split(idx_pool, test_size=0.10, stratify=y_all[idx_pool], random_state=42)
        # Oversample the 4 seen webcam signers 2x inside idx_tr to balance multi-signer domain signal
        seen_cam_in_tr = idx_tr[members_all[idx_tr] != "ASL_Raw"]
        idx_tr_bal = np.concatenate([idx_tr, seen_cam_in_tr])
        assert np.sum(members_all[idx_tr_bal] == held_out) == 0
        assert np.sum(members_all[idx_va] == held_out) == 0

        # --- 1. Train LandmarkMLP on Fold ---
        Xtr_m = np.vstack([X_mlp_all[idx_tr_bal], mirror_flat_63(X_mlp_all[idx_tr_bal])])
        ytr_m = np.concatenate([y_all[idx_tr_bal], y_all[idx_tr_bal]])
        scaler = StandardScaler().fit(Xtr_m)
        mean_m = scaler.mean_.astype(np.float32)
        scale_m = scaler.scale_.astype(np.float32)

        Xtr_ms = ((Xtr_m - mean_m) / scale_m).astype(np.float32)
        Xva_ms = ((X_mlp_all[idx_va] - mean_m) / scale_m).astype(np.float32)
        Xte_ms = ((X_mlp_all[test_mask] - mean_m) / scale_m).astype(np.float32)

        mlp = LandmarkMLP(63, (128, 64, 32), 28, 0.3).to(device)
        opt_m = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
        crit_m = nn.CrossEntropyLoss()
        dl_m = DataLoader(TensorDataset(torch.from_numpy(Xtr_ms), torch.from_numpy(ytr_m)), batch_size=512, shuffle=True)

        best_va_m, best_state_m = -1.0, None
        for _ in range(mlp_epochs):
            mlp.train()
            for xb, yb in dl_m:
                xb, yb = xb.to(device), yb.to(device)
                opt_m.zero_grad()
                loss = crit_m(mlp(xb), yb)
                loss.backward()
                opt_m.step()
            mlp.eval()
            with torch.no_grad():
                va_pred = mlp(torch.from_numpy(Xva_ms).to(device)).argmax(1).cpu().numpy()
                va_acc = float(np.mean(va_pred == y_all[idx_va]))
                if va_acc > best_va_m:
                    best_va_m = va_acc
                    best_state_m = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

        mlp.load_state_dict(best_state_m)
        mlp.eval()
        with torch.no_grad():
            pred_m_te = mlp(torch.from_numpy(Xte_ms).to(device)).argmax(1).cpu().numpy()

        yt_te = y_all[test_mask]
        acc_m = float(accuracy_score(yt_te, pred_m_te))
        f1_m = float(f1_score(yt_te, pred_m_te, labels=list(range(28)), average="macro", zero_division=0))

        # --- 2. Train ST-Hybrid on Fold ---
        st_net = TorchSTHybridTrainable(num_classes=28, embed_dim=128, dropout=0.15).to(device)
        opt_s = torch.optim.AdamW(st_net.parameters(), lr=1e-3, weight_decay=1e-4)
        sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=st_epochs, eta_min=1e-5)
        crit_s = nn.CrossEntropyLoss(label_smoothing=0.05)

        Xtr_s_base = X_st_all[idx_tr_bal]
        ytr_s_base = y_all[idx_tr_bal]
        Xva_s = torch.from_numpy(X_st_all[idx_va]).to(device)
        Xte_s = torch.from_numpy(X_st_all[test_mask]).to(device)

        rng_s = np.random.default_rng(42)
        best_va_s, best_state_s = -1.0, None
        bs_s = 512
        for _ in range(st_epochs):
            st_net.train()
            perm = rng_s.permutation(len(Xtr_s_base))
            X_ep = augment_batch_vectorized(Xtr_s_base[perm], rng_s)
            y_ep = ytr_s_base[perm]
            for i in range(0, len(X_ep), bs_s):
                xb = torch.from_numpy(X_ep[i : i + bs_s]).to(device)
                yb = torch.from_numpy(y_ep[i : i + bs_s]).to(device)
                opt_s.zero_grad()
                loss = crit_s(st_net(xb), yb)
                loss.backward()
                opt_s.step()
            sched_s.step()

            st_net.eval()
            with torch.no_grad():
                va_preds = []
                for i in range(0, len(Xva_s), 512):
                    va_preds.append(st_net(Xva_s[i : i + 512]).argmax(1).cpu().numpy())
                va_acc_s = float(np.mean(np.concatenate(va_preds) == y_all[idx_va]))
                if va_acc_s > best_va_s:
                    best_va_s = va_acc_s
                    best_state_s = {k: v.cpu().clone() for k, v in st_net.state_dict().items()}

        st_net.load_state_dict(best_state_s)
        st_net.eval()
        with torch.no_grad():
            pred_s_te = st_net(Xte_s).argmax(1).cpu().numpy()

        acc_s = float(accuracy_score(yt_te, pred_s_te))
        f1_s = float(f1_score(yt_te, pred_s_te, labels=list(range(28)), average="macro", zero_division=0))

        fold_entry = {
            "unseen_signer": held_out,
            "n_unseen_samples": int(np.sum(test_mask)),
            "train_samples": len(idx_tr),
            "val_samples": len(idx_va),
            "mlp": {
                "accuracy_pct": round(acc_m * 100.0, 2),
                "macro_f1_pct": round(f1_m * 100.0, 2),
                "correct": int(np.sum(pred_m_te == yt_te)),
            },
            "st_hybrid": {
                "accuracy_pct": round(acc_s * 100.0, 2),
                "macro_f1_pct": round(f1_s * 100.0, 2),
                "correct": int(np.sum(pred_s_te == yt_te)),
            },
        }
        fold_results.append(fold_entry)
        print(
            f"  [Unseen Signer: {held_out:5s} | n={fold_entry['n_unseen_samples']:3d}] "
            f"MLP Acc={fold_entry['mlp']['accuracy_pct']:6.2f}% (F1={fold_entry['mlp']['macro_f1_pct']:6.2f}%) | "
            f"ST-Hybrid Acc={fold_entry['st_hybrid']['accuracy_pct']:6.2f}% (F1={fold_entry['st_hybrid']['macro_f1_pct']:6.2f}%)"
        )

    mlp_accs = [f["mlp"]["accuracy_pct"] for f in fold_results]
    mlp_f1s = [f["mlp"]["macro_f1_pct"] for f in fold_results]
    st_accs = [f["st_hybrid"]["accuracy_pct"] for f in fold_results]
    st_f1s = [f["st_hybrid"]["macro_f1_pct"] for f in fold_results]

    tot_unseen = sum(f["n_unseen_samples"] for f in fold_results)
    pooled_mlp_acc = sum(f["mlp"]["correct"] for f in fold_results) / tot_unseen * 100.0
    pooled_st_acc = sum(f["st_hybrid"]["correct"] for f in fold_results) / tot_unseen * 100.0

    loso_summary = {
        "task": "2.1b_leave_one_signer_out_5fold",
        "device_used": str(device),
        "total_unseen_webcam_samples_pooled": tot_unseen,
        "folds": fold_results,
        "aggregate_across_5_signers": {
            "mlp": {
                "mean_accuracy_pct": round(float(np.mean(mlp_accs)), 2),
                "std_accuracy_pct": round(float(np.std(mlp_accs, ddof=1)), 2),
                "mean_macro_f1_pct": round(float(np.mean(mlp_f1s)), 2),
                "std_macro_f1_pct": round(float(np.std(mlp_f1s, ddof=1)), 2),
                "pooled_micro_accuracy_pct": round(pooled_mlp_acc, 2),
            },
            "st_hybrid": {
                "mean_accuracy_pct": round(float(np.mean(st_accs)), 2),
                "std_accuracy_pct": round(float(np.std(st_accs, ddof=1)), 2),
                "mean_macro_f1_pct": round(float(np.mean(st_f1s)), 2),
                "std_macro_f1_pct": round(float(np.std(st_f1s, ddof=1)), 2),
                "pooled_micro_accuracy_pct": round(pooled_st_acc, 2),
            },
        },
    }

    for p in (
        OUTPUT_DIR / "loso_5signer_landmark_eval.json",
        STATICSL_DIR / "reports" / "phase2" / "loso_5signer_landmark_eval.json",
    ):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(loso_summary, f, indent=2, ensure_ascii=False)

    agg = loso_summary["aggregate_across_5_signers"]
    print("-" * 72)
    print(f"  LOSO 5-Signer Mean ± Std -> MLP: {agg['mlp']['mean_accuracy_pct']:.2f}% ± {agg['mlp']['std_accuracy_pct']:.2f}% | ST-Hybrid: {agg['st_hybrid']['mean_accuracy_pct']:.2f}% ± {agg['st_hybrid']['std_accuracy_pct']:.2f}%")
    return loso_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--yolo_ckpt",
        type=str,
        default=str(STATICSL_DIR / "checkpoints" / "model_yolo11n_best.pt"),
        help="Path to YOLOv11n .pt checkpoint (pass Auto V2 best.pt on Colab for 28-class RGB eval)",
    )
    parser.add_argument("--st_loso_epochs", type=int, default=12)
    parser.add_argument("--mlp_loso_epochs", type=int, default=25)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (STATICSL_DIR / "reports" / "phase2").mkdir(parents=True, exist_ok=True)

    run_part_a_unified_3model_image_eval(Path(args.yolo_ckpt))
    run_part_b_loso_5signers(st_epochs=args.st_loso_epochs, mlp_epochs=args.mlp_loso_epochs)


if __name__ == "__main__":
    main()
