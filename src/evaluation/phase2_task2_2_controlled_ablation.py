#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Task 2.2 — True Controlled Single-Factor Ablation Study for ST-Hybrid (5 Configurations × 18 Epochs)
====================================================================================================
Holds 100% of experimental conditions strictly constant:
- Exact Hybrid 5/3/2 split (`seed = 42`: Train 30,538 / Val 18,323 / Test 12,211 on 28 hand classes)
- Exact `normalize_12_9` Palm-Scale Invariant Normalization
- Exact Light Skeleton Augmentation (`rotation_range_deg=12.0`, `scale_range=(0.93, 1.07)`,
  `jitter_std=0.008`, `joint_dropout_prob=0.03`, `mirror_prob=0.5`)
- Exact Optimizer (`AdamW(weight_decay=1e-4)` + `CosineAnnealingLR(lr=1e-3 -> 1e-5)`)
- Exact 18 epochs (`seed = 42`), with `joint_pos_emb` (21×128) and `finger_topo_emb` (6×128)
  properly registered as gradient-trained embedding parameters (fixing Keras 3's frozen constant
  tensor issue when passing raw `tf.constant` to `layers.Embedding`).

Evaluates the 5 controlled single-factor variants:
1. `1_full_st_hybrid`          : Full proposed ST-Hybrid (Topology Emb + Gated Fusion + Stream C + Label Smooth 0.05)
2. `2_wo_finger_topology`      : Removes `finger_topo_emb` (keeps `joint_pos_emb` + Gated Fusion + Stream C + LS 0.05)
3. `3_wo_gated_fusion`         : Replaces `GatedFusion` with `Concat + Dense(128, gelu)` (keeps Topology + Stream C + LS 0.05)
4. `4_wo_stream_c_orientation` : Removes `orient_proj` Stream C (keeps Topology + Gated Fusion + LS 0.05)
5. `5_wo_label_smoothing`      : Sets `label_smoothing = 0.0` (keeps full architecture; tests direct effect on Accuracy, ECE, Coverage!)

Outputs:
- `ablation_controlled.json` (Test Acc, Macro F1, Weighted F1, Webcam 368 Acc, Val Loss, ECE-15, Brier, AURC, Cov@95% Acc)
- `fig_ablation_controlled.png` (300 DPI Okabe-Ito publication chart)
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

if str(STATICSL_DIR) not in sys.path:
    sys.path.insert(0, str(STATICSL_DIR))

from src.evaluation.phase2_task1_1_unified_eval import wilson_ci_95
from src.evaluation.phase2_task1_2_risk_coverage_ece import (
    compute_aurc_exact,
    compute_brier_and_nll,
    compute_ece_and_bins,
    evaluate_at_equal_coverages,
)

ASL_CLASSES_29 = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "nothing", "space"]
HAND_CLASSES_28 = [chr(c) for c in range(ord("A"), ord("Z") + 1)] + ["del", "space"]
FEATURE_COLS = [f"r{i}" for i in range(63)]


def set_all_seeds(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_12_9_batch(raw_N_63: np.ndarray) -> np.ndarray:
    """Vectorized exact `normalize_12_9` over shape (N, 63) -> (N, 21, 3)."""
    X = raw_N_63.astype(np.float32).reshape(-1, 21, 3)
    origin = X[:, 0:1, :]
    translated = X - origin
    ref_dist = np.linalg.norm(translated[:, 0, :] - translated[:, 9, :], axis=-1, keepdims=True)
    safe_dist = np.where(ref_dist > 1e-6, ref_dist, 1.0)[:, :, None]
    scaled = np.where(ref_dist[:, :, None] > 1e-6, translated / safe_dist, translated)
    return scaled.astype(np.float32)


def augment_batch_vectorized(
    X_norm: np.ndarray,
    rng: np.random.Generator,
    rotation_range_deg: float = 12.0,
    scale_range: Tuple[float, float] = (0.93, 1.07),
    jitter_std: float = 0.008,
    joint_dropout_prob: float = 0.03,
    mirror_prob: float = 0.5,
) -> np.ndarray:
    """Vectorized exact replica of `src/preprocessing/augmentation.py:augment_landmarks_light`."""
    N = len(X_norm)
    aug = X_norm.copy()

    # 1. Planar XY rotation in [-12, +12] deg
    angles = np.deg2rad(rng.uniform(-rotation_range_deg, rotation_range_deg, size=(N,)).astype(np.float32))
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)
    x_old = aug[:, :, 0].copy()
    y_old = aug[:, :, 1].copy()
    aug[:, :, 0] = x_old * cos_a[:, None] - y_old * sin_a[:, None]
    aug[:, :, 1] = x_old * sin_a[:, None] + y_old * cos_a[:, None]

    # 2. Uniform scaling in [0.93, 1.07]
    scales = rng.uniform(scale_range[0], scale_range[1], size=(N, 1, 1)).astype(np.float32)
    aug *= scales

    # 3. Gaussian jitter (wrist damped by 0.2)
    noise = rng.normal(0.0, jitter_std, size=aug.shape).astype(np.float32)
    noise[:, 0, :] *= 0.2
    aug += noise

    # 4. Joint dropout perturbation on non-wrist joints 1..20
    drop_mask = rng.uniform(0.0, 1.0, size=(N, 20, 1)) < joint_dropout_prob
    perturb = rng.normal(0.0, jitter_std * 2.5, size=(N, 20, 3)).astype(np.float32)
    aug[:, 1:, :] += perturb * drop_mask

    # 5. Horizontal mirror flip (x -> -x) with prob 0.5
    mirr_mask = rng.uniform(0.0, 1.0, size=(N, 1)) < mirror_prob
    aug[:, :, 0] = np.where(mirr_mask, -aug[:, :, 0], aug[:, :, 0])

    return aug.astype(np.float32)


class STHybridAblationNet(nn.Module):
    """
    Exact architectural implementation of Optimized ST-Hybrid with clean single-factor switches:
    - `use_finger_topo`: toggles trainable `finger_topo_emb` (6 × 128 = 768 params)
    - `use_gated_fusion`: toggles `GatedFusion` vs `Concat + Dense(128, gelu)`
    - `use_stream_c_orient`: toggles `Stream C` palm orientation branch (`mid_mcp - wrist`)
    Automatically uses CUDA on Google Colab T4/L4 GPU or multi-core CPU locally.
    """

    def __init__(
        self,
        use_finger_topo: bool = True,
        use_gated_fusion: bool = True,
        use_stream_c_orient: bool = True,
        num_classes: int = 29,
        embed_dim: int = 128,
        num_heads: int = 4,
        mlp_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.use_finger_topo = use_finger_topo
        self.use_gated_fusion = use_gated_fusion
        self.use_stream_c_orient = use_stream_c_orient

        self.joint_proj = nn.Linear(3, embed_dim)
        self.joint_pos_emb = nn.Embedding(21, embed_dim)
        self.register_buffer("joint_ids", torch.arange(21, dtype=torch.long))

        if use_finger_topo:
            self.finger_topo_emb = nn.Embedding(6, embed_dim)
            self.register_buffer(
                "finger_ids",
                torch.tensor([0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5], dtype=torch.long),
            )

        # Stream A: Local Finger Kinematics (Conv1D + Residual)
        self.local_conv1 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.ln_c1 = nn.LayerNorm(embed_dim, eps=1e-6)
        self.local_conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.ln_c2 = nn.LayerNorm(embed_dim, eps=1e-6)

        # Stream B: Global Spatial Transformer
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        # Fusion of Stream A & Stream B
        if use_gated_fusion:
            self.gate_dense = nn.Linear(embed_dim * 2, embed_dim)
            self.gate_proj = nn.Linear(embed_dim, embed_dim)
            self.fusion_norm = nn.LayerNorm(embed_dim, eps=1e-6)
        else:
            self.ungated_dense = nn.Linear(embed_dim * 2, embed_dim)
            self.fusion_norm = nn.LayerNorm(embed_dim, eps=1e-6)

        # Stream C: Global Hand Orientation Feature
        if use_stream_c_orient:
            self.orient_proj = nn.Linear(3, 32)
            rep_in_dim = embed_dim + 32
        else:
            rep_in_dim = embed_dim

        # Classification Head
        self.fc_rep = nn.Linear(rep_in_dim, 128)
        self.ln_head = nn.LayerNorm(128, eps=1e-6)
        self.head_drop = nn.Dropout(dropout)
        self.cls_head = nn.Linear(128, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.joint_proj(inputs) + self.joint_pos_emb(self.joint_ids)
        if self.use_finger_topo:
            x = x + self.finger_topo_emb(self.finger_ids)

        c1 = F.gelu(self.local_conv1(x.transpose(1, 2)).transpose(1, 2))
        c1 = self.ln_c1(c1 + x)
        c2 = F.gelu(self.local_conv2(c1.transpose(1, 2)).transpose(1, 2))
        local_vec = self.ln_c2(c2 + c1).mean(dim=1)

        global_vec = self.transformer(x).mean(dim=1)

        if self.use_gated_fusion:
            gate = torch.sigmoid(self.gate_dense(torch.cat([local_vec, global_vec], dim=-1)))
            fused = gate * local_vec + (1.0 - gate) * global_vec
            fused_vec = self.fusion_norm(F.gelu(self.gate_proj(fused)) + fused)
        else:
            fused_vec = self.fusion_norm(F.gelu(self.ungated_dense(torch.cat([local_vec, global_vec], dim=-1))))

        if self.use_stream_c_orient:
            orient_vec = inputs[:, 9, :] - inputs[:, 0, :]
            orient_feat = F.gelu(self.orient_proj(orient_vec))
            full_rep = torch.cat([fused_vec, orient_feat], dim=-1)
        else:
            full_rep = fused_vec

        h = self.head_drop(self.ln_head(F.gelu(self.fc_rep(full_rep))))
        return self.cls_head(h)


def plot_ablation_results(results_list: List[Dict], save_paths: List[Path]):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
    plt.rcParams["figure.dpi"] = 300

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5))

    short_labels = [r["short_label"] for r in results_list]
    test_accs = [r["test_12211"]["accuracy_pct"] for r in results_list]
    macro_f1s = [r["test_12211"]["macro_f1_pct"] for r in results_list]
    webcam_accs = [r["webcam_368_accuracy_pct"] for r in results_list]
    eces = [r["calibration"]["ece_pct"] for r in results_list]
    cov95_accs = [r["selective_cov95_accuracy_pct"] for r in results_list]

    x = np.arange(len(results_list), dtype=float)
    w = 0.26

    # Panel A: Accuracy, Macro F1, and Webcam Accuracy
    ax1.bar(x - w, test_accs, width=w, color="#0072B2", edgecolor="black", linewidth=0.55, label="Test Accuracy — 12.211 mẫu (%)")
    ax1.bar(x, macro_f1s, width=w, color="#009E73", edgecolor="black", linewidth=0.55, hatch="//", label="Macro F1 — 28 lớp (%)")
    ax1.bar(x + w, webcam_accs, width=w, color="#E69F00", edgecolor="black", linewidth=0.55, hatch="..", label="Webcam 5 thành viên — 368 mẫu (%)")

    for xi, ta, wa in zip(x, test_accs, webcam_accs):
        ax1.text(xi - w, ta + 0.55, f"{ta:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0072B2")
        ax1.text(xi + w, wa + 0.55, f"{wa:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9A3412")

    ax1.set_title("A. Tác động từng thành phần lên Accuracy & Macro F1", fontsize=11.5, fontweight="bold", pad=48)
    ax1.set_ylabel("Điểm số (%)", fontsize=10.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, rotation=18, ha="right", fontsize=8.8)
    ymin_a = max(55.0, min(webcam_accs) - 8.0)
    ax1.set_ylim(ymin_a, 105.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=8.4, frameon=True)

    # Panel B: Calibration ECE (%) vs Selective Accuracy @ 95% Coverage
    ax2_twin = ax2.twinx()
    ax2.bar(x - 0.18, eces, width=0.34, color="#D55E00", alpha=0.82, edgecolor="black", linewidth=0.55, hatch="//", label="ECE 15-bins (%) [Cột trái — thấp là tốt]")
    ax2_twin.plot(x + 0.18, cov95_accs, "o--", color="#0072B2", linewidth=2.2, markersize=6.5, label="Accepted Acc @ 95% Cov (%) [Trục phải]")

    for xi, ev in zip(x, eces):
        ax2.text(xi - 0.18, ev + 0.14, f"{ev:.2f}%", ha="center", va="bottom", fontsize=8.2, color="#9A3412", fontweight="bold")

    ax2.set_title("B. Hiệu chuẩn xác suất (ECE) & Độ chính xác tại 95% Độ phủ", fontsize=11.5, fontweight="bold", pad=48)
    ax2.set_ylabel("Expected Calibration Error — ECE (%)", fontsize=10.2, color="#9A3412")
    ax2_twin.set_ylabel("Accepted Accuracy @ 95% Coverage (%)", fontsize=10.2, color="#0072B2")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, rotation=18, ha="right", fontsize=8.8)
    ax2.set_ylim(0, max(eces) * 1.35 + 0.5)
    ax2_twin.set_ylim(min(cov95_accs) - 0.45, 100.15)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.spines["top"].set_visible(False)
    ax2_twin.spines["top"].set_visible(False)

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=1, fontsize=8.4, frameon=True)

    plt.tight_layout()
    for p in save_paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_controlled_ablation(epochs: int = 18, batch_size: int = 256):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (STATICSL_DIR / "reports" / "phase2").mkdir(parents=True, exist_ok=True)
    (STATICSL_DIR / "plots" / "phase2").mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    if device.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))

    print("=" * 72)
    print(f"TASK 2.2: TRUE CONTROLLED ABLATION STUDY (5 CONFIGS × {epochs} EPOCHS | device={device})")
    print("=" * 72)

    label_to_id29 = {c: i for i, c in enumerate(ASL_CLASSES_29)}

    df_train = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "train.csv")
    df_val = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "val.csv")
    df_test_full = pd.read_csv(STATICSL_DIR / "data" / "hybrid_manifest" / "test.csv")
    df_test_28 = df_test_full[df_test_full["label"] != "nothing"].copy().reset_index(drop=True)
    df_test_28["member_clean"] = df_test_28["member"].fillna("ASL_Raw").astype(str)

    X_train_norm = normalize_12_9_batch(df_train[FEATURE_COLS].values)
    y_train_idx = np.array([label_to_id29[l] for l in df_train["label"]], dtype=np.int64)

    X_val_norm = normalize_12_9_batch(df_val[FEATURE_COLS].values)
    y_val_idx = np.array([label_to_id29[l] for l in df_val["label"]], dtype=np.int64)

    X_test_28 = normalize_12_9_batch(df_test_28[FEATURE_COLS].values)
    y_test_str = df_test_28["label"].values.astype(str)
    y_test_idx29 = np.array([label_to_id29[l] for l in y_test_str], dtype=np.int64)
    webcam_mask = (df_test_28["member_clean"] != "ASL_Raw").values

    variants = [
        {
            "id": "1_full_st_hybrid",
            "title": "Full ST-Hybrid (Proposed)",
            "short_label": "Full ST-Hybrid\n(Đề xuất)",
            "use_finger_topo": True,
            "use_gated_fusion": True,
            "use_stream_c_orient": True,
            "label_smoothing": 0.05,
        },
        {
            "id": "2_wo_finger_topology",
            "title": "w/o Finger Topology Embedding",
            "short_label": "w/o Finger\nTopology Emb",
            "use_finger_topo": False,
            "use_gated_fusion": True,
            "use_stream_c_orient": True,
            "label_smoothing": 0.05,
        },
        {
            "id": "3_wo_gated_fusion",
            "title": "w/o Gated Fusion (Concat + Dense)",
            "short_label": "w/o Gated Fusion\n(Concat+Dense)",
            "use_finger_topo": True,
            "use_gated_fusion": False,
            "use_stream_c_orient": True,
            "label_smoothing": 0.05,
        },
        {
            "id": "4_wo_stream_c_orientation",
            "title": "w/o Stream C (Orientation Vector)",
            "short_label": "w/o Stream C\n(Orientation)",
            "use_finger_topo": True,
            "use_gated_fusion": True,
            "use_stream_c_orient": False,
            "label_smoothing": 0.05,
        },
        {
            "id": "5_wo_label_smoothing",
            "title": "w/o Label Smoothing (ε = 0.0)",
            "short_label": "w/o Label\nSmoothing (ε=0)",
            "use_finger_topo": True,
            "use_gated_fusion": True,
            "use_stream_c_orient": True,
            "label_smoothing": 0.0,
        },
    ]

    results = []
    full_correct_vec = None

    X_val_t = torch.from_numpy(X_val_norm).to(device)
    y_val_t = torch.from_numpy(y_val_idx).to(device)
    X_test_t = torch.from_numpy(X_test_28).to(device)

    for v in variants:
        set_all_seeds(42)
        rng = np.random.default_rng(42)

        model = STHybridAblationNet(
            use_finger_topo=v["use_finger_topo"],
            use_gated_fusion=v["use_gated_fusion"],
            use_stream_c_orient=v["use_stream_c_orient"],
            num_classes=29,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        steps_per_epoch = int(np.ceil(len(X_train_norm) / batch_size))
        total_steps = steps_per_epoch * epochs
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=1e-5)
        crit = nn.CrossEntropyLoss(label_smoothing=v["label_smoothing"])

        print(f"\n>>> Training [{v['title']}] (trainable_params={n_params:,}, label_smoothing={v['label_smoothing']})...")
        t0 = time.time()
        best_state = None
        best_val_acc = -1.0
        best_val_loss = None
        best_epoch = 0

        for ep in range(1, epochs + 1):
            model.train()
            perm = rng.permutation(len(X_train_norm))
            X_ep = augment_batch_vectorized(X_train_norm[perm], rng)
            y_ep = y_train_idx[perm]

            for i in range(0, len(X_ep), batch_size):
                xb = torch.from_numpy(X_ep[i : i + batch_size]).to(device)
                yb = torch.from_numpy(y_ep[i : i + batch_size]).to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward()
                opt.step()
                sched.step()

            model.eval()
            val_loss_sum = 0.0
            val_corr = 0
            with torch.no_grad():
                for i in range(0, len(X_val_t), 512):
                    xvb = X_val_t[i : i + 512]
                    yvb = y_val_t[i : i + 512]
                    logits_v = model(xvb)
                    val_loss_sum += float(crit(logits_v, yvb).item()) * len(yvb)
                    val_corr += int((logits_v.argmax(dim=1) == yvb).sum().item())

            va_acc = val_corr / len(X_val_t)
            va_loss = val_loss_sum / len(X_val_t)
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_val_loss = va_loss
                best_epoch = ep
                best_state = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

            if ep in (1, 6, 12, epochs):
                print(f"    Epoch {ep:2d}/{epochs}: val_acc={va_acc*100:.2f}%, val_loss={va_loss:.4f}")

        train_sec = round(time.time() - t0, 2)
        model.load_state_dict(best_state)
        model.eval()

        # Evaluate on exact 12,211 Hybrid test samples
        probs_list = []
        with torch.no_grad():
            for i in range(0, len(X_test_t), 512):
                probs_list.append(torch.softmax(model(X_test_t[i : i + 512]), dim=-1).cpu().numpy())
        probs_29 = np.concatenate(probs_list, axis=0)

        pred_idx29 = np.argmax(probs_29, axis=1)
        pred_str = np.array([ASL_CLASSES_29[i] for i in pred_idx29], dtype=object)
        conf_max = np.max(probs_29, axis=1)
        corr_vec = (pred_str == y_test_str)

        n_corr = int(np.sum(corr_vec))
        acc = n_corr / len(y_test_str)
        ci_l, ci_h = wilson_ci_95(n_corr, len(y_test_str))
        macro_f1 = float(f1_score(y_test_str, pred_str, labels=HAND_CLASSES_28, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test_str, pred_str, labels=HAND_CLASSES_28, average="weighted", zero_division=0))
        webcam_acc = float(np.mean(corr_vec[webcam_mask]))

        ece_info = compute_ece_and_bins(conf_max, corr_vec.astype(np.int64), n_bins=15)
        brier_29, nll_29 = compute_brier_and_nll(probs_29, y_test_idx29)
        aurc_val, _, _ = compute_aurc_exact(conf_max, corr_vec.astype(np.int64))
        eq_cov = evaluate_at_equal_coverages(conf_max, corr_vec.astype(np.int64), [100.0, 95.0, 90.0])
        cov_tau95 = float(np.mean(conf_max >= 0.95) * 100.0)

        mcnemar_vs_full = None
        if v["id"] == "1_full_st_hybrid":
            full_correct_vec = corr_vec.copy()
        elif full_correct_vec is not None:
            n11 = int(np.sum(full_correct_vec & corr_vec))
            n10 = int(np.sum(full_correct_vec & ~corr_vec))
            n01 = int(np.sum(~full_correct_vec & corr_vec))
            n00 = int(np.sum(~full_correct_vec & ~corr_vec))
            p_val = float(mcnemar([[n11, n10], [n01, n00]], exact=False, correction=True).pvalue) if (n10 + n01) > 0 else 1.0
            mcnemar_vs_full = {
                "n_11": n11,
                "n_10_full_only": n10,
                "n_01_variant_only": n01,
                "n_00": n00,
                "p_value": p_val,
            }

        entry = {
            "variant_id": v["id"],
            "title": v["title"],
            "short_label": v["short_label"],
            "hyperparameters_locked": {
                "use_finger_topo": v["use_finger_topo"],
                "use_gated_fusion": v["use_gated_fusion"],
                "use_stream_c_orient": v["use_stream_c_orient"],
                "label_smoothing": v["label_smoothing"],
                "epochs": epochs,
                "batch_size": batch_size,
                "seed": 42,
            },
            "num_parameters": int(n_params),
            "best_epoch": best_epoch,
            "best_val_accuracy_pct": round(best_val_acc * 100.0, 4),
            "best_val_loss": round(best_val_loss, 5),
            "train_wall_seconds": train_sec,
            "test_12211": {
                "n_samples": 12211,
                "correct": n_corr,
                "errors": 12211 - n_corr,
                "accuracy_pct": round(acc * 100.0, 4),
                "wilson_95_ci_pct": [round(ci_l * 100.0, 4), round(ci_h * 100.0, 4)],
                "macro_f1_pct": round(macro_f1 * 100.0, 4),
                "weighted_f1_pct": round(weighted_f1 * 100.0, 4),
            },
            "webcam_368_accuracy_pct": round(webcam_acc * 100.0, 2),
            "calibration": {
                "ece_pct": ece_info["ece_pct"],
                "mce_pct": ece_info["mce_pct"],
                "mean_confidence_pct": round(ece_info["mean_confidence"] * 100.0, 2),
                "brier_score": round(brier_29, 5),
                "nll": round(nll_29, 5),
            },
            "aurc_x1e3": round(aurc_val * 1000.0, 4),
            "selective_cov95_accuracy_pct": eq_cov[1]["accepted_accuracy_pct"],
            "coverage_at_fixed_tau_0_95_pct": round(cov_tau95, 2),
            "mcnemar_vs_full_st_hybrid": mcnemar_vs_full,
        }
        results.append(entry)
        print(
            f"    [Result] Test Acc={entry['test_12211']['accuracy_pct']:.2f}% ({entry['test_12211']['errors']} err) | "
            f"Macro F1={entry['test_12211']['macro_f1_pct']:.2f}% | Webcam={entry['webcam_368_accuracy_pct']:.2f}% | "
            f"ECE={entry['calibration']['ece_pct']:.2f}% | Cov@τ=0.95={entry['coverage_at_fixed_tau_0_95_pct']:.2f}% ({train_sec}s)"
        )

    base_acc = results[0]["test_12211"]["accuracy_pct"]
    base_f1 = results[0]["test_12211"]["macro_f1_pct"]
    for r in results:
        r["delta_test_acc_pct_vs_full"] = round(r["test_12211"]["accuracy_pct"] - base_acc, 4)
        r["delta_macro_f1_pct_vs_full"] = round(r["test_12211"]["accuracy_pct"] if False else r["test_12211"]["macro_f1_pct"] - base_f1, 4)

    fig_paths = [
        OUTPUT_DIR / "fig_ablation_controlled.png",
        STATICSL_DIR / "plots" / "phase2" / "fig_ablation_controlled.png",
    ]
    plot_ablation_results(results, fig_paths)

    out_payload = {
        "task": "2.2_true_controlled_ablation_study",
        "protocol": {
            "seed": 42,
            "device": str(device),
            "train_samples": len(df_train),
            "val_samples": len(df_val),
            "test_hand_samples": 12211,
            "normalization": "normalize_12_9 (Palm-Scale Invariant)",
            "augmentation": "Light Skeleton Augmentation + Horizontal Mirror Flip (p=0.5)",
            "optimizer": "AdamW(lr=CosineAnnealingLR(1e-3 -> 1e-5), weight_decay=1e-4)",
            "epochs": epochs,
            "batch_size": batch_size,
        },
        "configurations": results,
        "figure_300dpi": str(fig_paths[0]),
    }

    for p in (
        OUTPUT_DIR / "ablation_controlled.json",
        STATICSL_DIR / "reports" / "phase2" / "ablation_controlled.json",
    ):
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out_payload, f, indent=2, ensure_ascii=False)

    print(f"\n[✓] Saved ablation_controlled.json & {fig_paths[0]}")
    return out_payload


def main():
    parser = argparse.ArgumentParser(description="True Controlled Single-Factor Ablation Study for ST-Hybrid")
    parser.add_argument("--epochs", type=int, default=18, help="Epochs per configuration (default: 18)")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size (default: 256)")
    args = parser.parse_args()
    run_controlled_ablation(epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
