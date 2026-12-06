"""Centralized path definitions for the reorganized 3-folder StaticSL repository (`MLP`, `STHybrid`, `YOLO`)."""
import os
import sys
from pathlib import Path

REPO_ROOT = Path(os.environ.get("STATICSL_ROOT", str(Path(__file__).resolve().parents[2])))

MLP_DIR = REPO_ROOT / "MLP"
STHYBRID_DIR = REPO_ROOT / "STHybrid"
YOLO_DIR = REPO_ROOT / "YOLO"
DATA_DIR = REPO_ROOT / "data"

COMP_DIR = REPO_ROOT / "comparison_results"
COMP_REPORTS_DIR = COMP_DIR / "reports"
COMP_PLOTS_DIR = COMP_DIR / "plots"
COMP_SCRIPTS_DIR = COMP_DIR / "scripts"

for _p in (str(STHYBRID_DIR), str(COMP_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
