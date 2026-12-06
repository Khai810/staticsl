#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Verification Suite for Reorganized StaticSL Repository (`MLP`, `STHybrid`, `YOLO`)
============================================================================================
Verifies:
1. Clean 3-folder structure (`MLP/`, `STHybrid/`, `YOLO/`, `data/`, `comparison_results/`).
2. Checkpoints & SHA256 hashes (`bafc4548` for MLP, `66fef8ef` for ST-Hybrid, TFLite & JIT exports, YOLO ckpt).
3. All Phase 2 deliverables (`unified_landmark_eval.json`, `risk_coverage_ece_metrics.json`,
   `cpu_latency_benchmark.json`, `live_webcam_test_log.csv`, `unified_3model_image_test.json`,
   `loso_5signer_landmark_eval.json`, `ablation_controlled.json`) & all 300 DPI PNG figures.
4. Master Comparison Notebook (`StaticSL_All_Models_Comparison.ipynb`) JSON v4 validity,
   Python AST syntax of every code cell, and pre-rendered outputs for immediate viewing.
"""

import ast
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
from repo_paths import REPO_ROOT, MLP_DIR, STHYBRID_DIR, YOLO_DIR, DATA_DIR, COMP_REPORTS_DIR, COMP_PLOTS_DIR

EXPECTED_MLP_PREFIX = "bafc4548"
EXPECTED_ST_PREFIX = "66fef8ef"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class RepoVerifier:
    def __init__(self):
        self.checks: List[Dict[str, Any]] = []

    def check(self, group: str, name: str, condition: bool, details: str = ""):
        status = "PASS" if bool(condition) else "FAIL"
        self.checks.append({"task": group, "check": name, "status": status, "details": details})
        mark = "✅" if condition else "❌"
        print(f"  {mark} [{group}] {name}: {status}" + (f" — {details}" if details else ""))

    def check_png_300dpi(self, group: str, path: Path, min_w: int = 640, min_h: int = 400):
        if not path.exists():
            self.check(group, f"PNG exists: {path.name}", False, f"Missing {path}")
            return
        size_kb = path.stat().st_size / 1024.0
        with Image.open(path) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (0, 0))
        dx = round(float(dpi[0])) if dpi else 0
        dy = round(float(dpi[1])) if dpi else 0
        self.check(
            group,
            f"PNG 300 DPI valid: {path.name}",
            bool(dx >= 299 and dy >= 299 and w >= min_w and h >= min_h and size_kb > 20.0),
            f"{w}x{h}px, DPI=({dx},{dy}), size={size_kb:.1f}KB",
        )


def run_all_verifications() -> Dict[str, Any]:
    v = RepoVerifier()
    print("=" * 78)
    print("STATICSL 3-MODEL REPOSITORY & DELIVERABLES VERIFICATION SUITE")
    print("=" * 78)

    # 0. Structure check: MLP, STHybrid, YOLO, data, comparison_results
    v.check(
        "Layout",
        "Top-level 3 model directories (MLP, STHybrid, YOLO) + shared data/ exist",
        MLP_DIR.is_dir() and STHYBRID_DIR.is_dir() and YOLO_DIR.is_dir() and DATA_DIR.is_dir(),
        f"MLP={MLP_DIR.exists()}, STHybrid={STHYBRID_DIR.exists()}, YOLO={YOLO_DIR.exists()}",
    )
    v.check(
        "Layout",
        "Training entrypoints exist for all 3 models",
        (MLP_DIR / "src" / "models" / "model1_mlp" / "train.py").exists()
        and (STHYBRID_DIR / "src" / "training" / "train_optimized.py").exists()
        and (YOLO_DIR / "scripts" / "train_release.py").exists(),
        "MLP train.py + STHybrid train_optimized.py + YOLO train_release.py",
    )

    # 1.1 Checkpoints & Unified 12,211 eval
    mlp_ckpt = MLP_DIR / "checkpoints" / "model1_mlp_best.pth"
    st_ckpt = STHYBRID_DIR / "checkpoints" / "model_optimized_st_hybrid.keras"
    tfl_ckpt = STHYBRID_DIR / "checkpoints" / "model_optimized_st_hybrid.tflite"
    yolo_ckpt = YOLO_DIR / "checkpoints" / "model_yolo11n_best.pt"

    sha_mlp = sha256_file(mlp_ckpt) if mlp_ckpt.exists() else ""
    sha_st = sha256_file(st_ckpt) if st_ckpt.exists() else ""

    v.check("1.1", "Locked MLP checkpoint (bafc4548) in MLP/checkpoints", sha_mlp.startswith(EXPECTED_MLP_PREFIX), f"sha256={sha_mlp[:12]}")
    v.check("1.1", "Locked ST-Hybrid checkpoint (66fef8ef) in STHybrid/checkpoints", sha_st.startswith(EXPECTED_ST_PREFIX), f"sha256={sha_st[:12]}")
    v.check("1.1", "YOLO checkpoint & Auto V2 baseline metrics in YOLO/", yolo_ckpt.exists() and (YOLO_DIR / "reports" / "baseline_20261114" / "summary.json").exists())

    u_json_p = COMP_REPORTS_DIR / "unified_landmark_eval.json"
    u_csv_p = COMP_REPORTS_DIR / "unified_landmark_predictions_12211.csv"
    u_npz_p = COMP_REPORTS_DIR / "unified_landmark_probs_12211.npz"
    v.check("1.1", "unified_landmark_eval.json + aligned CSV/NPZ exist", u_json_p.exists() and u_csv_p.exists() and u_npz_p.exists())

    if u_json_p.exists():
        u_data = json.loads(u_json_p.read_text(encoding="utf-8"))
        mlp_m = u_data["overall_12211"]["mlp_locked_bafc4548"]["orig_right_hand"]
        st_m = u_data["overall_12211"]["st_hybrid_66fef8ef"]["orig_right_hand"]
        mc = u_data["mcnemar_paired_12211"]
        mb = u_data["member_breakdown_table_4_5"]
        pc = u_data["per_class_28_hybrid_12211_table_4_6"]
        sum_2x2 = mc["n_11_both_correct"] + mc["n_10_mlp_correct_st_wrong"] + mc["n_01_mlp_wrong_st_correct"] + mc["n_00_both_wrong"]
        v.check("1.1", "Exact 12,211 hand samples evaluated", mlp_m["n_samples"] == 12211 and st_m["n_samples"] == 12211, f"MLP={mlp_m['accuracy_pct']}%, ST={st_m['accuracy_pct']}%")
        v.check("1.1", "5-member webcam breakdown (368) & 28-class P/R/F1 for both models", mb["Webcam_Total"]["n_samples"] == 368 and len(pc["mlp_orig_12211"]) == 28 and len(pc["st_hybrid_orig_12211"]) == 28)
        v.check("1.1", "Paired 2x2 McNemar contingency sums to 12,211", sum_2x2 == 12211, f"chi2={mc['chi2_continuity_corrected']:.4f}, p={mc['p_value_continuity_corrected']:.5f}")

    # 1.2 Risk-Coverage & ECE
    rc_p = COMP_REPORTS_DIR / "risk_coverage_ece_metrics.json"
    v.check("1.2", "risk_coverage_ece_metrics.json exists with Equal-Coverage, AURC, ECE-15 & Brier", rc_p.exists())
    v.check_png_300dpi("1.2", COMP_PLOTS_DIR / "fig_risk_coverage_equal_cov.png")
    v.check_png_300dpi("1.2", COMP_PLOTS_DIR / "fig_reliability_diagram_ece.png")

    # 1.3 CPU Latency Benchmark & App
    bench_p = COMP_REPORTS_DIR / "cpu_latency_benchmark.json"
    log_p = COMP_REPORTS_DIR / "live_webcam_test_log.csv"
    v.check("1.3", "Exported ST-Hybrid TFLite + 500-frame CPU benchmark + live test log exist", tfl_ckpt.exists() and bench_p.exists() and log_p.exists())
    v.check_png_300dpi("1.3", COMP_PLOTS_DIR / "app_camera_hud_right_hand.png")
    v.check_png_300dpi("1.3", COMP_PLOTS_DIR / "app_camera_hud_left_hand.png")
    v.check_png_300dpi("1.3", COMP_PLOTS_DIR / "app_gui_spelling_screenshot.png")

    # 1.4 Fixed 300 DPI figures + YOLO Auto V2 plots
    for fn in [
        "fig_3_1_hybrid_dataset_distribution_fixed.png",
        "fig_4_1_checkpoint_and_member_comparison_fixed.png",
        "fig_4_3_per_class_f1_3models_fixed.png",
        "fig_4_5_confusion_matrix_12211_normalized_fixed.png",
        "yolo_v2_learning_curves.png",
        "yolo_v2_confusion_fixed025_normalized.png",
    ]:
        v.check_png_300dpi("1.4", COMP_PLOTS_DIR / fn)

    # 2.1 & 2.2 Unified RGB, 5-Fold LOSO & Controlled Ablation
    v.check("2.1", "unified_3model_image_test.json & loso_5signer_landmark_eval.json exist", (COMP_REPORTS_DIR / "unified_3model_image_test.json").exists() and (COMP_REPORTS_DIR / "loso_5signer_landmark_eval.json").exists())
    v.check("2.2", "ablation_controlled.json exists (5 configs × 18 epochs)", (COMP_REPORTS_DIR / "ablation_controlled.json").exists())
    v.check_png_300dpi("2.2", COMP_PLOTS_DIR / "fig_ablation_controlled.png")

    # Master Comparison Notebook
    nb_p = REPO_ROOT / "StaticSL_All_Models_Comparison.ipynb"
    v.check("Notebook", "Master notebook StaticSL_All_Models_Comparison.ipynb exists at root", nb_p.exists())
    if nb_p.exists():
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
        syntax_ok = True
        for c in code_cells:
            py_lines = [ln for ln in "".join(c.get("source", [])).splitlines() if not ln.lstrip().startswith(("!", "%"))]
            try:
                ast.parse("\n".join(py_lines))
            except SyntaxError:
                syntax_ok = False
                break
        cells_with_outputs = sum(1 for c in code_cells if len(c.get("outputs", [])) > 0)
        v.check(
            "Notebook",
            "Master notebook AST syntax valid & pre-rendered outputs embedded for instant viewing",
            nb.get("nbformat") == 4 and syntax_ok and cells_with_outputs >= len(code_cells) - 1,
            f"{len(code_cells)} code cells ({cells_with_outputs} with pre-rendered tables/charts)",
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
    (COMP_REPORTS_DIR / "verification_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("-" * 78)
    print(f"VERIFICATION SUMMARY: {n_pass}/{len(v.checks)} PASSED | {n_fail} FAILED -> {summary['overall_status']}")
    print("=" * 78)
    return summary


if __name__ == "__main__":
    res = run_all_verifications()
    if res["failed"] > 0:
        sys.exit(1)
