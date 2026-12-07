"""Đánh giá YOLOv11n Auto V3 theo kiểu phân loại, để so được với MLP / ST-Hybrid.

Mỗi ảnh: lấy hộp có confidence cao nhất (>= conf) làm dự đoán lớp.
Không có hộp nào -> dự đoán `nothing` (NO_DETECTION được tính là sai với ảnh có tay).

Hai bước, không được đảo thứ tự:
  1) Chọn ngưỡng trên VAL:
     python scripts/eval_auto_v3.py --weights best.pt --data DATA_DIR --split val --sweep
  2) Chạy TEST đúng một lần với ngưỡng đã chọn:
     python scripts/eval_auto_v3.py --weights best.pt --data DATA_DIR --split test --conf 0.25

Kết quả ghi vào --out (JSON + CSV dự đoán). Chỉ số chính:
  - hand_*: chỉ ảnh có tay (bỏ lớp nothing) -> tương ứng tập "12.211" của nhóm khi split=test
  - all_*:  toàn bộ ảnh kể cả nothing
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "del", "nothing", "space"]
NOTHING = CLASSES.index("nothing")


def predict(weights: str, data: Path, split: str, imgsz: int, batch: int, min_conf: float) -> pd.DataFrame:
    from ultralytics import YOLO

    samples = pd.read_csv(data / "samples.csv")
    samples = samples[samples.split == split].reset_index(drop=True)
    model = YOLO(weights)
    top_cls, top_conf = [], []
    paths = [str(data / p) for p in samples.image]
    for i in range(0, len(paths), batch):
        for r in model.predict(paths[i:i + batch], imgsz=imgsz, conf=min_conf, iou=0.7, verbose=False):
            if len(r.boxes):
                j = int(r.boxes.conf.argmax())
                top_cls.append(int(r.boxes.cls[j]))
                top_conf.append(float(r.boxes.conf[j]))
            else:
                top_cls.append(-1)
                top_conf.append(0.0)
    samples["top_cls"], samples["top_conf"] = top_cls, top_conf
    return samples


def score(df: pd.DataFrame, conf: float) -> dict:
    pred = np.where(df.top_conf.to_numpy() >= conf, df.top_cls.to_numpy(), NOTHING)
    true = df.class_id.to_numpy()

    def block(mask: np.ndarray) -> dict:
        t, p = true[mask], pred[mask]
        f1s = []
        for c in sorted(set(t)):
            tp = int(((p == c) & (t == c)).sum())
            fp = int(((p == c) & (t != c)).sum())
            fn = int(((p != c) & (t == c)).sum())
            f1s.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        return dict(n=int(mask.sum()), accuracy=float((t == p).mean()), macro_f1=float(np.mean(f1s)))

    hand = true != NOTHING
    out = dict(conf=conf, hand=block(hand), all=block(np.ones_like(hand)),
               no_detection_on_hand=int(((pred == NOTHING) & hand).sum()))
    per_class = {}
    for c in sorted(set(true)):
        m = true == c
        per_class[CLASSES[c]] = dict(n=int(m.sum()), recall=float((pred[m] == c).mean()))
    out["per_class_recall"] = per_class
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--sweep", action="store_true", help="chỉ dùng với --split val")
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--out", type=Path, default=Path("eval_auto_v3"))
    args = ap.parse_args()
    if args.sweep and args.split != "val":
        raise SystemExit("Chỉ được quét ngưỡng trên val; test chạy một lần với --conf đã chọn")

    args.out.mkdir(parents=True, exist_ok=True)
    df = predict(args.weights, args.data, args.split, args.imgsz, args.batch, min_conf=0.05)
    df.to_csv(args.out / f"predictions_{args.split}.csv", index=False)

    if args.sweep:
        grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
        results = [score(df, c) for c in grid]
        best = max(results, key=lambda r: (r["hand"]["macro_f1"], r["hand"]["accuracy"], r["conf"]))
        for r in results:
            print(f"conf={r['conf']:.2f}  acc={r['hand']['accuracy']:.4f}  macroF1={r['hand']['macro_f1']:.4f}  no_det={r['no_detection_on_hand']}")
        report = dict(split="val", selected_conf=best["conf"], selection="max hand macro-F1, then accuracy, then higher conf",
                      selected=best, sweep=results)
        print("Ngưỡng chọn trên val:", best["conf"])
    else:
        report = dict(split=args.split, **score(df, args.conf))
        h = report["hand"]
        print(f"{args.split}: n={h['n']} acc={h['accuracy']:.4f} macroF1={h['macro_f1']:.4f} no_det={report['no_detection_on_hand']}")
    report["weights"] = str(args.weights)
    (args.out / f"metrics_{args.split}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
