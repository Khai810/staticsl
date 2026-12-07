"""YOLOv11n Auto V3 — chạy trọn gói trên Kaggle (GPU T4, Internet bật).

1) Clone repo nhóm Khai810/staticsl (data/raw + data/hybrid_manifest, commit 318bbcef).
2) Dựng dataset đúng bộ chia 50/30/20 của nhóm: 30.538 / 18.323 / 12.217 ảnh.
   Hộp = min/max 21 landmark MediaPipe của nhóm, nới 15% mỗi phía; `nothing` = nhãn rỗng.
3) Train 50 epoch (siêu tham số Auto V2, batch 32, AMP).
4) Chọn ngưỡng confidence trên VAL. TEST không chạy (RUN_TEST = False).
Kết quả nằm trong /kaggle/working/auto_v3/.
"""
import json, os, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "del", "nothing", "space"]
SPLITS = ("train", "val", "test")
EXPECTED = {"train": 30538, "val": 18323, "test": 12217}
COMMIT = "318bbcef3"
RUN_TEST = False


def box_from_landmarks(pts):
    low, high = pts[:, :2].min(0), pts[:, :2].max(0)
    pad = (high - low) * 0.15
    x1, y1 = np.clip(low - pad, 0, 1)
    x2, y2 = np.clip(high + pad, 0, 1)
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def build_samples(repo: Path, manifest_dir: Path) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        df = pd.read_csv(manifest_dir / f"{split}.csv")
        pts = df[[f"r{i}" for i in range(63)]].to_numpy(float).reshape(-1, 21, 3)
        for i, (label, f, m) in enumerate(df[["label", "source_file", "member"]].itertuples(index=False)):
            label = str(label)
            member = m if isinstance(m, str) else ""
            rel = (f"data/raw/custom_captured/{member}_dataset/{label}/{f}" if member
                   else f"data/raw/asl-alphabet/asl_alphabet_train/asl_alphabet_train/{label}/{f}")
            box = "" if label == "nothing" else " ".join(f"{v:.6f}" for v in box_from_landmarks(pts[i]))
            stem = f"{label}__{member or 'kaggle'}__{Path(f).stem}".replace(" ", "_").replace("(", "").replace(")", "")
            rows.append(dict(split=split, label=label, class_id=CLASSES.index(label), member=member,
                             source_file=f, repo_path=rel, box=box,
                             image=f"images/{split}/{stem}{Path(f).suffix.lower()}",
                             label_file=f"labels/{split}/{stem}.txt"))
    s = pd.DataFrame(rows)
    assert s.split.value_counts().to_dict() == EXPECTED, s.split.value_counts().to_dict()
    assert not s.image.duplicated().any()
    return s


def materialize(s: pd.DataFrame, repo: Path, out: Path):
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for r in s.itertuples(index=False):
        shutil.copyfile(repo / r.repo_path, out / r.image)
        (out / r.label_file).write_text(f"{r.class_id} {r.box}\n" if r.box else "")
    s.to_csv(out / "samples.csv", index=False)
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                                   + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))


def predict_top1(weights, data: Path, s: pd.DataFrame, batch=64):
    from ultralytics import YOLO
    model = YOLO(str(weights))
    cls, conf = [], []
    paths = [str(data / p) for p in s.image]
    for i in range(0, len(paths), batch):
        for r in model.predict(paths[i:i + batch], imgsz=320, conf=0.05, iou=0.7, verbose=False):
            if len(r.boxes):
                j = int(r.boxes.conf.argmax()); cls.append(int(r.boxes.cls[j])); conf.append(float(r.boxes.conf[j]))
            else:
                cls.append(-1); conf.append(0.0)
    s = s.copy(); s["top_cls"], s["top_conf"] = cls, conf
    return s


def score(s: pd.DataFrame, thr: float):
    nothing = CLASSES.index("nothing")
    pred = np.where(s.top_conf.to_numpy() >= thr, s.top_cls.to_numpy(), nothing)
    true = s.class_id.to_numpy()

    def block(mask):
        t, p = true[mask], pred[mask]
        f1 = []
        for c in sorted(set(t)):
            tp = ((p == c) & (t == c)).sum(); fp = ((p == c) & (t != c)).sum(); fn = ((p != c) & (t == c)).sum()
            f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
        return dict(n=int(mask.sum()), accuracy=float((t == p).mean()), macro_f1=float(np.mean(f1)))

    hand = true != nothing
    return dict(conf=thr, hand=block(hand), all=block(np.ones_like(hand)),
                no_detection_on_hand=int(((pred == nothing) & hand).sum()),
                per_class_recall={CLASSES[c]: float((pred[true == c] == c).mean()) for c in sorted(set(true))})


def main():
    W = Path("/kaggle/working/auto_v3"); W.mkdir(parents=True, exist_ok=True)
    repo, data = Path("/tmp/staticsl"), Path("/tmp/asl_yolo11n_team532_auto_v3")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.178"], check=True)
    if not repo.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--sparse", "--no-checkout",
                        "https://github.com/Khai810/staticsl", str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "sparse-checkout", "set", "data/raw", "data/hybrid_manifest"], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", COMMIT], check=True)
    s = build_samples(repo, repo / "data/hybrid_manifest")
    if not (data / "data.yaml").exists():
        materialize(s, repo, data)
    s.to_csv(W / "samples.csv", index=False)
    print({sp: len(os.listdir(data / "images" / sp)) for sp in SPLITS}, flush=True)

    import torch
    from ultralytics import YOLO
    assert torch.cuda.is_available(), "Bật GPU T4 trong Settings → Accelerator"
    run = W / "runs" / "team532"
    last = run / "weights" / "last.pt"
    if last.exists():
        YOLO(str(last)).train(resume=True)
    else:
        YOLO("yolo11n.pt").train(
            data=str(data / "data.yaml"), project=str(W / "runs"), name="team532", exist_ok=False,
            epochs=50, imgsz=320, batch=32, seed=42, deterministic=True, workers=4,
            optimizer="SGD", lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, cos_lr=False,
            warmup_epochs=3.0, warmup_momentum=0.8, warmup_bias_lr=0.1, nbs=64, amp=True,
            patience=0, close_mosaic=0, cache=False, rect=False, plots=True, save=True, save_period=10,
            degrees=12.0, scale=0.07, translate=0.0, shear=0.0, perspective=0.0,
            fliplr=0.0, flipud=0.0, mosaic=0.0, mixup=0.0, copy_paste=0.0, erasing=0.0,
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, auto_augment=None)

    best = run / "weights" / "best.pt"
    val = predict_top1(best, data, s[s.split == "val"])
    val.to_csv(W / "predictions_val.csv", index=False)
    sweep = [score(val, round(t, 2)) for t in np.arange(0.05, 0.96, 0.05)]
    sel = max(sweep, key=lambda r: (r["hand"]["macro_f1"], r["hand"]["accuracy"], r["conf"]))
    (W / "metrics_val.json").write_text(json.dumps(dict(selected_conf=sel["conf"], selected=sel, sweep=sweep), indent=2))
    print("VAL chọn conf", sel["conf"], sel["hand"], flush=True)

    if RUN_TEST:
        test = predict_top1(best, data, s[s.split == "test"])
        test.to_csv(W / "predictions_test.csv", index=False)
        (W / "metrics_test.json").write_text(json.dumps(score(test, sel["conf"]), indent=2))


if __name__ == "__main__" and Path("/kaggle").exists():
    main()
