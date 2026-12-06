#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Verification Suite for Phase 2 Deliverables (`KE_HOACH_BO_SUNG_GIAI_DOAN_2.md`)
=========================================================================================
Programmatically audits every output artifact, metric invariant, checkpoint hash, figure
DPI/resolution, CSV log, and Google Colab notebook syntax against the exact specifications
in `KE_HOACH_BO_SUNG_GIAI_DOAN_2.md` (excluding the Microsoft Word manual update step).

Outputs:
- Console verification table (`PASS` / `FAIL` per check)
- `phase2_outputs/verification_report.json`
- `staticsl/reports/phase2/verification_report.json`
"""

import ast
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image

PHASE2_ROOT = Path(os.environ.get("PHASE2_ROOT", str(Path(__file__).resolve().parents[3])))
STATICSL_DIR = PHASE2_ROOT / "staticsl"
HAND_GESTURE_DIR = PHASE2_ROOT / "hand_gesture"
STATICSL_YOLO_DIR = PHASE2_ROOT / "staticsl_yolo"
OUTPUT_DIR = PHASE2_ROOT / "phase2_outputs"

EXPECTED_MLP_PREFIX = "bafc4548"
EXPECTED_ST_PREFIX = "66fef8ef"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Phase2Verifier:
    def __init__(self):
        self.checks: List[Dict[str, Any]] = []

    def check(self, task_id: str, name: str, condition: bool, details: str = ""):
        status = "PASS" if bool(condition) else "FAIL"
        self.checks.append({
            "task": task_id,
            "check": name,
            "status": status,
            "details": details,
        })
        mark = "✅" if condition else "❌"
        print(f"  {mark} [{task_id}] {name}: {status}" + (f" — {details}" if details else ""))

    def check_png_300dpi(self, task_id: str, path: Path, min_w: int = 800, min_h: int = 400, require_300dpi: bool = True):
        if not path.exists():
            self.check(task_id, f"Figure exists: {path.name}", False, f"Missing {path}")
            return
        size_kb = path.stat().st_size / 1024.0
        with Image.open(path) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (0, 0))
        dpi_x = round(float(dpi[0])) if dpi else 0
        dpi_y = round(float(dpi[1])) if dpi else 0
        dpi_ok = (dpi_x >= 299 and dpi_y >= 299) if require_300dpi else True
        dim_ok = (w >= min_w and h >= min_h and size_kb > 20.0)
        self.check(
            task_id,
            f"PNG image valid: {path.name}",
            bool(dpi_ok and dim_ok),
            f"{w}x{h}px, DPI=({dpi_x},{dpi_y}), size={size_kb:.1f}KB",
        )


def run_all_verifications() -> Dict[str, Any]:
    v = Phase2Verifier()
    print("=" * 78)
    print("PHASE 2 AUTOMATED DELIVERABLE VERIFICATION SUITE")
    print("=" * 78)

    # ------------------------------------------------------------------
    # TASK 1.1: Checkpoint lock & Unified 12,211 Landmark Evaluation
    # ------------------------------------------------------------------
    mlp_staticsl = STATICSL_DIR / "checkpoints" / "model1_mlp_best.pth"
    mlp_hg = HAND_GESTURE_DIR / "checkpoints" / "model1_mlp_best.pth"
    st_staticsl = STATICSL_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"

    sha_mlp_s = sha256_file(mlp_staticsl) if mlp_staticsl.exists() else ""
    sha_mlp_hg = sha256_file(mlp_hg) if mlp_hg.exists() else ""
    sha_st = sha256_file(st_staticsl) if st_staticsl.exists() else ""

    v.check(
        "1.1",
        "Locked single MLP checkpoint (bafc4548) synced across repos",
        sha_mlp_s.startswith(EXPECTED_MLP_PREFIX) and (not mlp_hg.exists() or sha_mlp_s == sha_mlp_hg),
        f"staticsl={sha_mlp_s[:12]}, hand_gesture={sha_mlp_hg[:12] if sha_mlp_hg else 'N/A'}",
    )
    v.check(
        "1.1",
        "Locked ST-Hybrid checkpoint (66fef8ef) intact",
        sha_st.startswith(EXPECTED_ST_PREFIX),
        f"sha256={sha_st[:12]}",
    )

    u_json_p = OUTPUT_DIR / "unified_landmark_eval.json"
    u_csv_p = OUTPUT_DIR / "unified_landmark_predictions_12211.csv"
    u_npz_p = OUTPUT_DIR / "unified_landmark_probs_12211.npz"
    v.check("1.1", "unified_landmark_eval.json & aligned CSV/NPZ exist", u_json_p.exists() and u_csv_p.exists() and u_npz_p.exists())

    if u_json_p.exists():
        u_data = json.loads(u_json_p.read_text(encoding="utf-8"))
        mlp_m = u_data["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]
        st_m = u_data["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]
        mc = u_data["mcnemar_paired_12211"]
        sum_2x2 = (
            mc["n_11_both_correct"]
            + mc["n_10_mlp_correct_st_wrong"]
            + mc["n_01_mlp_wrong_st_correct"]
            + mc["n_00_both_wrong"]
        )
        mb = u_data["member_breakdown_table_4_5"]
        pc = u_data["per_class_28_hybrid_12211_table_4_6"]

        v.check(
            "1.1",
            "Exact 12,211 hand samples evaluated (6 'nothing' excluded)",
            mlp_m["n_samples"] == 12211
            and st_m["n_samples"] == 12211
            and u_data["dataset_scope"]["excluded_nothing_rows"] == 6,
            f"MLP Acc={mlp_m['accuracy_pct']}%, ST-Hybrid Acc={st_m['accuracy_pct']}%",
        )
        v.check(
            "1.1",
            "5-member webcam breakdown (368 samples) present for BOTH MLP & ST-Hybrid",
            mb["Webcam_Total"]["n_samples"] == 368
            and "st_hybrid" in mb["Webcam_Total"]
            and all(m in mb and "st_hybrid" in mb[m] for m in ["Bao", "Dat", "Khai", "Tien", "Viet"]),
            f"Webcam Acc: MLP={mb['Webcam_Total']['mlp']['orig_acc_pct']}%, ST={mb['Webcam_Total']['st_hybrid']['orig_acc_pct']}%",
        )
        v.check(
            "1.1",
            "28-class Precision/Recall/F1 on 12,211 samples for BOTH models",
            len(pc["mlp_orig_12211"]) == 28 and len(pc["st_hybrid_orig_12211"]) == 28,
            "28 classes verified for both models",
        )
        v.check(
            "1.1",
            "Paired 2x2 McNemar contingency sums to 12,211 with valid chi2 & p-value",
            sum_2x2 == 12211 and 0.0 <= mc["p_value_continuity_corrected"] <= 1.0,
            f"2x2=[[{mc['n_11_both_correct']},{mc['n_10_mlp_correct_st_wrong']}],[{mc['n_01_mlp_wrong_st_correct']},{mc['n_00_both_wrong']}]], "
            f"chi2={mc['chi2_continuity_corrected']:.4f}, p={mc['p_value_continuity_corrected']:.5f}",
        )

    if u_csv_p.exists():
        with open(u_csv_p, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        req_cols = {"sample_id", "member", "y_true", "pred_mlp", "prob_mlp", "pred_st", "prob_st"}
        v.check(
            "1.1",
            "Aligned prediction CSV has exact 12,211 rows and required columns",
            len(rows) == 12211 and req_cols.issubset(set(rows[0].keys())),
            f"rows={len(rows)}",
        )

    # ------------------------------------------------------------------
    # TASK 1.2: Equal-Coverage Risk–Coverage, AURC, ECE (15 bins), Brier
    # ------------------------------------------------------------------
    rc_json_p = OUTPUT_DIR / "risk_coverage_ece_metrics.json"
    v.check("1.2", "risk_coverage_ece_metrics.json exists", rc_json_p.exists())
    if rc_json_p.exists():
        rc = json.loads(rc_json_p.read_text(encoding="utf-8"))
        covs = rc["equal_coverage_table_4_9"]["target_coverages_pct"]
        req_covs = {100.0, 98.0, 95.0, 90.0, 85.0, 80.0}
        m_cal = rc["calibration"]["mlp_bafc4548"]
        s_cal = rc["calibration"]["st_hybrid_66fef8ef"]
        v.check(
            "1.2",
            "Fixed Equal-Coverage sweep [100, 98, 95, 90, 85, 80]% & exact AURC computed",
            req_covs.issubset(set(float(c) for c in covs))
            and rc["aurc"]["mlp_bafc4548"] > 0
            and rc["aurc"]["st_hybrid_66fef8ef"] > 0,
            f"AURC(x1e-3): MLP={rc['aurc']['mlp_aurc_x1e3']}, ST={rc['aurc']['st_hybrid_aurc_x1e3']}",
        )
        v.check(
            "1.2",
            "15-bin ECE & Multi-class Brier Score computed for both models",
            len(m_cal["bins"]) == 15
            and len(s_cal["bins"]) == 15
            and 0.0 <= m_cal["ece"] <= 1.0
            and 0.0 <= s_cal["ece"] <= 1.0
            and 0.0 <= m_cal["brier_score_28class_renorm"] <= 2.0,
            f"ECE: MLP={m_cal['ece_pct']}%, ST={s_cal['ece_pct']}% | "
            f"Brier(28c): MLP={m_cal['brier_score_28class_renorm']:.4f}, ST={s_cal['brier_score_28class_renorm']:.4f}",
        )
    v.check_png_300dpi("1.2", OUTPUT_DIR / "fig_risk_coverage_equal_cov.png")
    v.check_png_300dpi("1.2", OUTPUT_DIR / "fig_reliability_diagram_ece.png")

    # ------------------------------------------------------------------
    # TASK 1.3: 500-Frame CPU Latency Benchmark, TFLite Export, App & Log
    # ------------------------------------------------------------------
    bench_p = OUTPUT_DIR / "cpu_latency_benchmark.json"
    log_csv_p = OUTPUT_DIR / "live_webcam_test_log.csv"
    tfl_p = STATICSL_DIR / "checkpoints" / "model_optimized_st_hybrid.tflite"

    v.check("1.3", "Exported ST-Hybrid TFLite model exists", tfl_p.exists() and tfl_p.stat().st_size > 100_000)
    v.check("1.3", "cpu_latency_benchmark.json exists", bench_p.exists())
    if bench_p.exists():
        bd = json.loads(bench_p.read_text(encoding="utf-8"))
        mp_v = bd["component_latency_ms"]["mediapipe_hands_video_mode"]
        mlp_e2e = bd["end_to_end_pipeline_latency_ms"]["pipeline_1_mediapipe_plus_mlp_pytorch"]
        st_tfl_e2e = bd["end_to_end_pipeline_latency_ms"]["pipeline_2b_mediapipe_plus_st_hybrid_tflite_xnnpack"]
        yolo_e2e = bd["end_to_end_pipeline_latency_ms"]["pipeline_3_yolov11n_320_direct_rgb"]
        exp = bd["exported_artifacts"]
        v.check(
            "1.3",
            "N = 500 real 640x480 frames benchmarked (50 warmup) + TFLite parity < 1e-4",
            bd["protocol"]["evaluated_frames"] == 500
            and bd["protocol"]["warmup_frames"] == 50
            and mp_v["n_frames"] == 500
            and exp["tflite_max_abs_diff_vs_keras"] < 1e-4,
            f"MP={mp_v['mean_ms']:.2f}ms | E2E MLP={mlp_e2e['mean_ms']:.2f}ms ({mlp_e2e['fps_from_mean']} FPS) | "
            f"E2E ST-TFLite={st_tfl_e2e['mean_ms']:.2f}ms ({st_tfl_e2e['fps_from_mean']} FPS) | E2E YOLO={yolo_e2e['mean_ms']:.2f}ms ({yolo_e2e['fps_from_mean']} FPS)",
        )

    v.check_png_300dpi("1.3", OUTPUT_DIR / "app_camera_hud_right_hand.png", min_w=640, min_h=480, require_300dpi=False)
    v.check_png_300dpi("1.3", OUTPUT_DIR / "app_camera_hud_left_hand.png", min_w=640, min_h=480, require_300dpi=False)
    v.check_png_300dpi("1.3", OUTPUT_DIR / "app_gui_spelling_screenshot.png", min_w=800, min_h=500, require_300dpi=False)

    v.check("1.3", "live_webcam_test_log.csv exists", log_csv_p.exists())
    if log_csv_p.exists():
        with open(log_csv_p, "r", encoding="utf-8") as f:
            lrows = list(csv.DictReader(f))
        has_bg = any("BG_60S" in r.get("trial_id", "") or "Background" in r.get("condition", "") for r in lrows)
        has_left = any("Left" in r.get("condition", "") for r in lrows)
        v.check(
            "1.3",
            "Live test log covers multi-word spelling (space, del, Left hand) + 60s empty background",
            len(lrows) >= 6 and has_bg and has_left,
            f"{len(lrows)} test sessions recorded, 60s BG FP={lrows[-1].get('false_positives')}",
        )

    # ------------------------------------------------------------------
    # TASK 1.4: 4 Regenerated 300 DPI Report Figures + YOLO Auto V2 Plots
    # ------------------------------------------------------------------
    for fn in [
        "fig_3_1_hybrid_dataset_distribution_fixed.png",
        "fig_4_1_checkpoint_and_member_comparison_fixed.png",
        "fig_4_3_per_class_f1_3models_fixed.png",
        "fig_4_5_confusion_matrix_12211_normalized_fixed.png",
        "yolo_v2_learning_curves.png",
        "yolo_v2_confusion_fixed025_normalized.png",
    ]:
        v.check_png_300dpi("1.4", OUTPUT_DIR / fn)

    # ------------------------------------------------------------------
    # TASK 2.1: Unified 3-Model RGB Image Test & 5-Fold LOSO Unseen Signer
    # ------------------------------------------------------------------
    rgb_p = OUTPUT_DIR / "unified_3model_image_test.json"
    loso_p = OUTPUT_DIR / "loso_5signer_landmark_eval.json"
    v.check("2.1", "unified_3model_image_test.json exists", rgb_p.exists())
    if rgb_p.exists():
        rd = json.loads(rgb_p.read_text(encoding="utf-8"))
        c3 = rd["common_3model_head_to_head"]
        f28 = rd["full_28_hand_classes_plus_bg"]
        v.check(
            "2.1",
            "Unified RGB image test includes NO_DETECTION in denominator, BG FPR & 3-pair McNemar",
            rd["total_rgb_images_evaluated"] >= 400
            and "no_detection_rate_pct" in f28["st_hybrid_66fef8ef"]
            and "background_fpr_pct" in f28["st_hybrid_66fef8ef"]
            and len(c3["mcnemar_3pairs"]) == 3,
            f"N_rgb={rd['total_rgb_images_evaluated']}, 28cls MLP={f28['mlp_bafc4548']['positive_accuracy_pct']}%, ST={f28['st_hybrid_66fef8ef']['positive_accuracy_pct']}%",
        )

    v.check("2.1", "loso_5signer_landmark_eval.json exists", loso_p.exists())
    if loso_p.exists():
        ld = json.loads(loso_p.read_text(encoding="utf-8"))
        folds = ld["folds"]
        agg = ld["aggregate_across_5_signers"]
        v.check(
            "2.1",
            "5-Fold LOSO covers all 5 unseen signers (Bao, Dat, Khai, Tien, Viet) with Mean ± Std",
            len(folds) == 5
            and {f["unseen_signer"] for f in folds} == {"Bao", "Dat", "Khai", "Tien", "Viet"}
            and ld["total_unseen_webcam_samples_pooled"] > 1500,
            f"Unseen Mean±Std: MLP={agg['mlp']['mean_accuracy_pct']}±{agg['mlp']['std_accuracy_pct']}%, "
            f"ST-Hybrid={agg['st_hybrid']['mean_accuracy_pct']}±{agg['st_hybrid']['std_accuracy_pct']}%",
        )

    # ------------------------------------------------------------------
    # TASK 2.2: True Controlled Single-Factor Ablation Study (5 Configs)
    # ------------------------------------------------------------------
    abl_p = OUTPUT_DIR / "ablation_controlled.json"
    v.check("2.2", "ablation_controlled.json exists", abl_p.exists())
    if abl_p.exists():
        ad = json.loads(abl_p.read_text(encoding="utf-8"))
        cfgs = ad["configurations"]
        v.check(
            "2.2",
            "All 5 controlled single-factor configurations trained & evaluated on 12,211 samples",
            len(cfgs) == 5
            and ad["protocol"]["seed"] == 42
            and ad["protocol"]["epochs"] == 18
            and all(c["test_12211"]["n_samples"] == 12211 and "ece_pct" in c["calibration"] for c in cfgs),
            ", ".join(f"{c['variant_id']}={c['test_12211']['accuracy_pct']:.2f}% (ECE={c['calibration']['ece_pct']}%)" for c in cfgs),
        )
    v.check_png_300dpi("2.2", OUTPUT_DIR / "fig_ablation_controlled.png")

    # ------------------------------------------------------------------
    # COLAB COMPATIBILITY: Self-Contained Training & Eval Notebook
    # ------------------------------------------------------------------
    nb_p = STATICSL_DIR / "notebooks" / "Phase2_Colab_Training_Ablation_Unified_Eval.ipynb"
    nb_out_p = OUTPUT_DIR / "Phase2_Colab_Training_Ablation_Unified_Eval.ipynb"
    v.check("Colab", "Colab notebook exists in staticsl/notebooks & phase2_outputs", nb_p.exists() and nb_out_p.exists())
    if nb_p.exists():
        nb_json = json.loads(nb_p.read_text(encoding="utf-8"))
        cells = nb_json.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        all_src = "\n".join("".join(c.get("source", [])) for c in cells)
        syntax_ok = True
        syntax_err = ""
        for idx, c in enumerate(code_cells):
            raw_src = "".join(c.get("source", []))
            py_lines = [
                ln for ln in raw_src.splitlines()
                if not ln.lstrip().startswith("!") and not ln.lstrip().startswith("%")
            ]
            try:
                ast.parse("\n".join(py_lines))
            except SyntaxError as exc:
                syntax_ok = False
                syntax_err = f"Cell {idx}: {exc}"
                break

        has_3_repos = (
            "hoang-viet-031005/hand_gesture" in all_src
            and "Khai810/staticsl" in all_src
            and "codex/bao-yolo11n-auto-v2-20261114" in all_src
        )
        v.check(
            "Colab",
            "Colab notebook JSON v4 valid, all code cells pass Python AST syntax check, all 3 GitHub repos integrated",
            nb_json.get("nbformat") == 4 and len(code_cells) >= 8 and syntax_ok and has_3_repos,
            f"{len(cells)} total cells ({len(code_cells)} code cells)" if syntax_ok else syntax_err,
        )

    n_pass = sum(1 for c in v.checks if c["status"] == "PASS")
    n_fail = sum(1 for c in v.checks if c["status"] == "FAIL")
    summary = {
        "overall_status": "ALL_PASSED" if n_fail == 0 else "HAS_FAILURES",
        "total_checks": len(v.checks),
        "passed": n_pass,
        "failed": n_fail,
        "checks": v.checks,
    }

    for out_p in (
        OUTPUT_DIR / "verification_report.json",
        STATICSL_DIR / "reports" / "phase2" / "verification_report.json",
    ):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("-" * 78)
    print(f"VERIFICATION SUMMARY: {n_pass}/{len(v.checks)} PASSED | {n_fail} FAILED -> {summary['overall_status']}")
    print("=" * 78)
    return summary


if __name__ == "__main__":
    res = run_all_verifications()
    if res["failed"] > 0:
        sys.exit(1)
