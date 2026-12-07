"""Paired McNemar: YOLOv11n Auto V3 vs LandmarkMLP / ST-Hybrid on the shared 12,211-sample test set.

Inputs
- YOLO: results/auto_v3_test_cpu_local/predictions_test.csv (scripts/eval_auto_v3.py, conf 0.15)
- Landmark models: staticsl comparison_results/reports/st_hybrid_eps0_predictions_12211.csv
  (branch st-hybrid-eps0-followup), export it first:
  git -C staticsl show origin/st-hybrid-eps0-followup:comparison_results/reports/st_hybrid_eps0_predictions_12211.csv > results/auto_v3_test_cpu_local/team_preds_12211.csv
Rows are matched on (source_file, label); all 12,211 must match.
"""
import json
import math
from pathlib import Path

import pandas as pd
import yaml

CONF = 0.15
OUT = Path("results/auto_v3_test_cpu_local")


def mcnemar(a, b, name_a, name_b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    k = n10 + n01
    chi = (abs(n10 - n01) - 1) ** 2 / k if k else 0.0
    p = math.erfc(math.sqrt(chi / 2)) if k else 1.0
    p_exact = min(1.0, 2 * sum(math.comb(k, i) for i in range(min(n10, n01) + 1)) / 2 ** k) if k else 1.0
    return dict(pair=f"{name_a} vs {name_b}", n=int(len(a)), acc_a=round(a.mean() * 100, 2), acc_b=round(b.mean() * 100, 2),
                n10_a_only=n10, n01_b_only=n01, chi2_corrected=round(chi, 2), p_corrected=p, p_exact=p_exact)


def main():
    names = yaml.safe_load(open("data/processed/asl_yolo11n_team532_auto_v3/data.yaml", encoding="utf-8"))["names"]
    names = names if isinstance(names, list) else [names[k] for k in sorted(names)]
    y = pd.read_csv(OUT / "predictions_test.csv")
    y = y[y.label != "nothing"].copy()
    y["pred_yolo"] = [names[int(c)] if c >= 0 and s >= CONF else "nothing" for c, s in zip(y.top_cls, y.top_conf)]
    t = pd.read_csv(OUT / "team_preds_12211.csv")
    m = t.merge(y[["source_file", "label", "pred_yolo"]], left_on=["source_file", "y_true"], right_on=["source_file", "label"])
    assert len(m) == len(t) == 12211, len(m)
    cy = m.y_true == m.pred_yolo
    web = m.member != "ASL_Raw"
    res = []
    for col, nm in [("correct_mlp", "LandmarkMLP"), ("correct_st_eps005", "ST-Hybrid eps=0.05"), ("correct_st_eps0", "ST-Hybrid eps=0")]:
        res.append(mcnemar(m[col] == 1, cy, nm, "YOLOv11n Auto V3"))
        res.append(mcnemar((m[col] == 1)[web], cy[web], nm + " (webcam 368)", "YOLOv11n Auto V3 (webcam 368)"))
    (OUT / "mcnemar_v3_vs_landmark.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
