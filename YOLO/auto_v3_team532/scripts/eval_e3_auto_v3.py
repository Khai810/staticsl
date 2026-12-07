"""E3 re-run for YOLOv11n Auto V3 on the team's 445-image RGB test set.

The 445 images are rebuilt by the team's own `build_heldout_rgb_test_set()` logic
(Khai810/staticsl, branch st-hybrid-eps0-followup, phase2_task2_1_unified_image_and_loso.py)
and listed in E3_test_set_445/e3_manifest_445_leakcheck_v3.csv (with SHA256 overlap flags
against Auto V3 train/val/test).

Scoring is a line-for-line copy of the team's `score_image_predictions` (NO_DETECTION kept in
the denominator, 'nothing' prediction on a hand image = no detection, background FPR on the 27
'nothing' images). Prediction settings match scripts/eval_auto_v3.py: imgsz 320, iou 0.7,
top-confidence box. Primary threshold conf=0.15 was chosen on V3 val before E3; 0.25 and 0.05
are reported for parity with the team's E3 script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HAND_CLASSES_28 = [chr(c) for c in range(65, 91)] + ["del", "space"]
CONFS = (0.15, 0.25, 0.05)


def wilson_ci_95(k: int, n: int):
    if n == 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def score_image_predictions(y_true, y_pred, supported):
    pos_mask = [yt in supported for yt in y_true]
    bg_mask = [yt == "nothing" for yt in y_true]
    yt_pos = np.array([yt for yt, m in zip(y_true, pos_mask) if m], dtype=object)
    yp_pos = np.array([yp for yp, m in zip(y_pred, pos_mask) if m], dtype=object)
    n_pos = len(yt_pos)
    n_nodet = int(np.sum((yp_pos == "NO_DETECTION") | (yp_pos == "nothing")))
    n_acc = n_pos - n_nodet
    n_corr = int(np.sum(yt_pos == yp_pos))
    ci = wilson_ci_95(n_corr, n_pos)
    yp_bg = np.array([yp for yp, m in zip(y_pred, bg_mask) if m], dtype=object)
    n_bg = len(yp_bg)
    bg_fp = int(np.sum(~np.isin(yp_bg, ["NO_DETECTION", "nothing"]))) if n_bg else 0
    return {
        "n_positive_images": n_pos,
        "positive_correct": n_corr,
        "positive_errors_total": n_pos - n_corr,
        "no_detection_count": n_nodet,
        "no_detection_rate_pct": round(n_nodet / max(1, n_pos) * 100, 2),
        "coverage_pct": round(n_acc / max(1, n_pos) * 100, 2),
        "positive_accuracy_pct": round(n_corr / max(1, n_pos) * 100, 2),
        "positive_wilson95_pct": [round(ci[0] * 100, 2), round(ci[1] * 100, 2)],
        "accepted_accuracy_pct": round(n_corr / n_acc * 100, 2) if n_acc else 0.0,
        "macro_f1_supported_pct": round(float(f1_score(yt_pos, yp_pos, labels=supported, average="macro", zero_division=0)) * 100, 2),
        "weighted_f1_supported_pct": round(float(f1_score(yt_pos, yp_pos, labels=supported, average="weighted", zero_division=0)) * 100, 2),
        "n_background_images": n_bg,
        "background_false_positives": bg_fp,
        "background_fpr_pct": round(bg_fp / max(1, n_bg) * 100, 2) if n_bg else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="E3_test_set_445/e3_manifest_445_leakcheck_v3.csv")
    ap.add_argument("--staticsl", default="staticsl")
    ap.add_argument("--weights", default="exports/auto_v3_team532/kaggle_output/auto_v3/runs/team532/weights/best.pt")
    ap.add_argument("--out", default="results/e3_auto_v3")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    from ultralytics import YOLO

    root = Path(args.staticsl)
    df = pd.read_csv(args.manifest)
    assert len(df) == 445, len(df)
    model = YOLO(args.weights)
    names = model.names
    missing = [c for c in HAND_CLASSES_28 if c not in set(names.values())]
    assert not missing, f"checkpoint lacks classes {missing}"

    top_lbl, top_conf, n_boxes = [], [], []
    for p in df.image_path:
        # rect=False: square 320x320 letterbox, same as training (rect: false) and the val/test
        # batches used to pick conf=0.15. Single-image default (rect=True) pads 1280x720 webcam
        # frames to 320x192 and changes predictions on webcam images.
        r = model.predict(str(root / p), imgsz=320, conf=0.05, iou=0.7, rect=False, device=args.device, verbose=False)[0]
        if r.boxes is not None and len(r.boxes):
            confs = r.boxes.conf.cpu().numpy()
            i = int(np.argmax(confs))
            top_lbl.append(str(names[int(r.boxes.cls[i])]))
            top_conf.append(float(confs[i]))
            n_boxes.append(len(confs))
        else:
            top_lbl.append("NO_DETECTION")
            top_conf.append(0.0)
            n_boxes.append(0)
    df["yolo_top_label"], df["yolo_top_conf"], df["yolo_n_boxes_ge005"] = top_lbl, top_conf, n_boxes
    for c in CONFS:
        df[f"pred_conf_{c:.2f}"] = [l if s >= c else "NO_DETECTION" for l, s in zip(top_lbl, top_conf)]

    leaked = df.in_v3_train | df.in_v3_val
    subsets = {
        "all_445": np.ones(len(df), bool),
        "clean_no_trainval_duplicate": ~leaked.values,
        "webcam_5_members": (df.source_group != "asl_alphabet_test").values,
        "kaggle_asl_test": (df.source_group == "asl_alphabet_test").values,
    }
    for m in ["Bao", "Dat", "Khai", "Tien", "Viet"]:
        subsets[f"member_{m}"] = (df.member == m).values

    out = {
        "task": "E3 re-run: YOLOv11n Auto V3 on unified 445 RGB images",
        "weights": args.weights,
        "weights_sha256": hashlib.sha256(Path(args.weights).read_bytes()).hexdigest(),
        "predict": {"imgsz": 320, "iou": 0.7, "device": args.device, "rect": False, "letterbox": "square 320x320 (as training)", "rule": "top-confidence box; below threshold = NO_DETECTION"},
        "primary_conf": 0.15,
        "primary_conf_source": "chosen on Auto V3 val (exports/auto_v3_team532/test_eval/metrics_test.json), not tuned on E3",
        "n_images": int(len(df)),
        "n_positive": int((~df.is_background).sum()),
        "n_background": int(df.is_background.sum()),
        "trainval_duplicates_excluded_in_clean": df.loc[leaked, "file_name"].tolist(),
        "results": {},
    }
    for name, mask in subsets.items():
        sub = df[mask]
        out["results"][name] = {
            f"conf_{c:.2f}": score_image_predictions(sub.label.tolist(), sub[f"pred_conf_{c:.2f}"].tolist(), HAND_CLASSES_28)
            for c in CONFS
        }
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=True)
    (o / "e3_auto_v3_metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    df.to_csv(o / "e3_auto_v3_predictions_445.csv", index=False)
    for name in subsets:
        r = out["results"][name]["conf_0.15"]
        print(f"{name:32s} pos={r['n_positive_images']:3d} acc={r['positive_accuracy_pct']:6.2f}% "
              f"CI={r['positive_wilson95_pct']} nodet={r['no_detection_rate_pct']:5.2f}% "
              f"macroF1={r['macro_f1_supported_pct']:6.2f}% bg={r['n_background_images']} FPR={r['background_fpr_pct']:.2f}%")


if __name__ == "__main__":
    main()
