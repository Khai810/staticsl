#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluate all 3 best checkpoints on the exact 368 held-out webcam images of the 5 team members:
  - M1: LandmarkMLP (SHA256: bafc4548)
  - M2: ST-Hybrid (SHA256: 66fef8ef)
  - M3: YOLOv11n Auto V2 Epoch 45 (SHA256: 512e24b5, conf=0.25; also logs conf=0.05)

Generates:
  - `comparison_results/reports/yolo_auto_v2_5members_eval.json`
  - `comparison_results/plots/fig_3models_5members_best_ckpt.png` (300 DPI)
"""

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from repo_paths import COMP_PLOTS_DIR, COMP_REPORTS_DIR, DATA_DIR, REPO_ROOT, YOLO_DIR

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 300

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"    # M1: LandmarkMLP
C_ORANGE = "#E69F00"  # M2: ST-Hybrid
C_GREEN = "#009E73"   # M3: YOLOv11n Auto V2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_eval_and_plot() -> Dict:
    yolo_ckpt = YOLO_DIR / "checkpoints" / "yolo11n_auto_v2_best_macro_f1.pt"
    assert yolo_ckpt.exists(), f"Missing {yolo_ckpt}"
    yolo_sha = sha256_file(yolo_ckpt)
    assert yolo_sha.startswith("512e24b5"), f"Expected 512e24b5, got {yolo_sha}"

    test_csv = DATA_DIR / "hybrid_manifest" / "test.csv"
    df_test = pd.read_csv(test_csv)
    df_web = df_test[(df_test["member"].notna()) & (df_test["label"] != "nothing")].copy().reset_index(drop=True)
    assert len(df_web) == 368, f"Expected 368 positive webcam test samples, got {len(df_web)}"

    # Map source_file -> RGB path under data/raw/custom_captured
    cap_root = DATA_DIR / "raw" / "custom_captured"
    fname_to_path: Dict[str, Path] = {}
    for img_p in cap_root.rglob("*.jpg"):
        fname_to_path[img_p.name] = img_p

    img_paths: List[str] = []
    for fn in df_web["source_file"].astype(str):
        assert fn in fname_to_path, f"Missing raw webcam image: {fn}"
        img_paths.append(str(fname_to_path[fn]))

    # Load unified_landmark_eval.json for exact M1 & M2 accuracies on these 368 samples
    lm_eval = json.loads((COMP_REPORTS_DIR / "unified_landmark_eval.json").read_text(encoding="utf-8"))
    mb = lm_eval["member_breakdown_table_4_5"]

    # Run YOLOv11n Auto V2 (512e24b5) on the 368 images at conf=0.25 and conf=0.05
    model = YOLO(str(yolo_ckpt))
    names = model.names

    def eval_yolo_at_conf(conf_thr: float) -> Dict:
        preds: List[str] = []
        confs: List[float] = []
        # Predict in chunks for clean progress and memory safety
        for i in range(0, len(img_paths), 64):
            batch = img_paths[i : i + 64]
            results = model.predict(batch, imgsz=320, conf=conf_thr, verbose=False)
            for res in results:
                if res.boxes is None or len(res.boxes) == 0:
                    preds.append("NO_DETECTION")
                    confs.append(0.0)
                else:
                    b_confs = res.boxes.conf.cpu().numpy()
                    b_cls = res.boxes.cls.cpu().numpy().astype(int)
                    best_i = int(np.argmax(b_confs))
                    preds.append(str(names[b_cls[best_i]]))
                    confs.append(float(b_confs[best_i]))

        df_web[f"yolo_pred_{conf_thr}"] = preds
        df_web[f"yolo_conf_{conf_thr}"] = confs

        out: Dict[str, Dict] = {}
        for key in ["Webcam_Total", "Dat", "Bao", "Tien", "Khai", "Viet"]:
            sub = df_web if key == "Webcam_Total" else df_web[df_web["member"] == key]
            n = len(sub)
            y_t = sub["label"].values
            y_p = sub[f"yolo_pred_{conf_thr}"].values
            corr = int(np.sum(y_t == y_p))
            no_det = int(np.sum(y_p == "NO_DETECTION"))
            pred_nothing = int(np.sum(y_p == "nothing"))
            out[key] = {
                "n_samples": int(n),
                "correct": corr,
                "no_detection": no_det,
                "predicted_nothing": pred_nothing,
                "acc_pct": round(corr / n * 100.0, 2),
                "coverage_pct": round((n - no_det) / n * 100.0, 2),
            }
        return out

    yolo_025 = eval_yolo_at_conf(0.25)
    yolo_005 = eval_yolo_at_conf(0.05)

    report = {
        "yolo_checkpoint": str(yolo_ckpt.relative_to(REPO_ROOT)),
        "yolo_sha256": yolo_sha,
        "n_webcam_images": 368,
        "m1_mlp_bafc4548": {k: mb[k]["mlp"]["orig_acc_pct"] for k in ["Webcam_Total", "Dat", "Bao", "Tien", "Khai", "Viet"]},
        "m2_st_hybrid_66fef8ef": {k: mb[k]["st_hybrid"]["orig_acc_pct"] for k in ["Webcam_Total", "Dat", "Bao", "Tien", "Khai", "Viet"]},
        "m3_yolo_auto_v2_conf025": yolo_025,
        "m3_yolo_auto_v2_conf005": yolo_005,
    }

    rep_out = COMP_REPORTS_DIR / "yolo_auto_v2_5members_eval.json"
    rep_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot 3-model grouped bar chart on the exact 368 webcam images (5 members + TB Webcam)
    groups = [
        ("Webcam_Total", "TB Webcam\n(368)"),
        ("Dat", "Minh Đạt\n(99)"),
        ("Bao", "Gia Bảo\n(106)"),
        ("Tien", "Duy Tiến\n(56)"),
        ("Khai", "Quang Khải\n(63)"),
        ("Viet", "Hoàng Việt\n(44)"),
    ]
    mlp_vals = [mb[k]["mlp"]["orig_acc_pct"] for k, _ in groups]
    st_vals = [mb[k]["st_hybrid"]["orig_acc_pct"] for k, _ in groups]
    yolo_vals = [yolo_025[k]["acc_pct"] for k, _ in groups]

    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    x = np.arange(len(groups), dtype=float)
    x[1:] += 0.20  # visual separation between overall TB Webcam and individual members
    w = 0.26

    ax.bar(x - w, mlp_vals, width=w, color=C_BLUE, edgecolor="black", linewidth=0.6, label="M1: LandmarkMLP (bafc4548)")
    ax.bar(x, st_vals, width=w, color=C_ORANGE, edgecolor="black", linewidth=0.6, hatch="//", label="M2: ST-Hybrid (66fef8ef)")
    ax.bar(x + w, yolo_vals, width=w, color=C_GREEN, edgecolor="black", linewidth=0.6, hatch="..", label="M3: YOLOv11n Auto V2 (512e24b5, conf=0,25)")

    for xi, mv, sv, yv in zip(x, mlp_vals, st_vals, yolo_vals):
        ax.text(xi - w, mv + 1.2, f"{mv:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_BLUE)
        ax.text(xi, sv + 1.2, f"{sv:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#9A3412")
        ax.text(xi + w, yv + 1.2, f"{yv:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#065F46")

    ax.axvline(0.5 * (x[0] + x[1]), color="#475569", linestyle=":", linewidth=1.3, alpha=0.85)
    ax.set_title("Test Accuracy (%) của 3 Checkpoint tốt nhất trên 368 ảnh Webcam của 5 thành viên", fontsize=12.6, fontweight="bold", pad=36)
    ax.set_ylabel("Test Accuracy (%)", fontsize=10.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in groups], fontsize=9.8)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, fontsize=9.2, frameon=True)

    plt.tight_layout()
    plot_out = COMP_PLOTS_DIR / "fig_3models_5members_best_ckpt.png"
    fig.savefig(plot_out, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("\n--- 3-MODEL ACCURACY ON 368 HELD-OUT WEBCAM IMAGES (5 MEMBERS) ---")
    for k, _ in groups:
        print(
            f"  {k:13s} (n={yolo_025[k]['n_samples']:3d}): "
            f"MLP={mb[k]['mlp']['orig_acc_pct']:6.2f}% | "
            f"ST={mb[k]['st_hybrid']['orig_acc_pct']:6.2f}% | "
            f"YOLO_V2(0.25)={yolo_025[k]['acc_pct']:6.2f}% (no_det={yolo_025[k]['no_detection']}) | "
            f"YOLO_V2(0.05)={yolo_005[k]['acc_pct']:6.2f}%"
        )
    print(f"[✓] Saved report -> {rep_out}")
    print(f"[✓] Saved plot   -> {plot_out}")
    return report


if __name__ == "__main__":
    run_eval_and_plot()
