"""Dựng dataset YOLOv11n Auto V3 theo đúng bộ chia 50/30/20 của nhóm.

- Ảnh và tập (train/val/test) lấy y nguyên từ data/hybrid_manifest của repo nhóm
  (Khai810/staticsl), là bộ chia mà LandmarkMLP và ST-Hybrid dùng.
- Ghép ảnh gốc qua khóa (nhãn, tên file) với manifest YOLO 89.659 ảnh.
- Hộp = min/max 21 landmark MediaPipe của nhóm, nới 15% mỗi phía (giống vision.landmarks_box).
- Lớp `nothing` ghi file nhãn rỗng (ảnh nền); khi đánh giá, không phát hiện = `nothing`.

Chạy:
    python scripts/build_auto_v3_team532.py
    python scripts/build_auto_v3_team532.py --dry-run
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "del", "nothing", "space"]
SPLITS = ("train", "val", "test")
PADDING = 0.15


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def landmark_box(points: np.ndarray) -> tuple[list[float] | None, bool]:
    """Trả về hộp YOLO (cx, cy, w, h) chuẩn hóa và cờ bị cắt mép."""
    low, high = points[:, :2].min(0), points[:, :2].max(0)
    pad = (high - low) * PADDING
    x1, y1 = low - pad
    x2, y2 = high + pad
    clipped = min(x1, y1) < 0 or max(x2, y2) > 1
    x1, y1, x2, y2 = (float(np.clip(v, 0, 1)) for v in (x1, y1, x2, y2))
    if x2 <= x1 or y2 <= y1:
        return None, clipped
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], clipped


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap =argparse.ArgumentParser()
    ap.add_argument("--team-dir", default="data/external/staticsl_hybrid_manifest_318bbcef")
    ap.add_argument("--yolo-manifest", default="data/processed/asl_yolo11n_group_532_v1/manifest.jsonl")
    ap.add_argument("--out", default="data/processed/asl_yolo11n_team532_auto_v3")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    team_dir, out = ROOT / args.team_dir, ROOT / args.out

    lookup = {}
    for line in open(ROOT / args.yolo_manifest, encoding="utf-8"):
        r = json.loads(line)
        key = (r["label"], os.path.basename(r["source_path"]))
        if key in lookup:
            raise SystemExit(f"Khóa trùng trong manifest YOLO: {key}")
        lookup[key] = r

    rows, problems = [], collections.Counter()
    for split in SPLITS:
        df = pd.read_csv(team_dir / f"{split}.csv")
        pts = df[[f"r{i}" for i in range(63)]].to_numpy(float).reshape(-1, 21, 3)
        for i, rec in enumerate(df[["label", "source_file", "member"]].itertuples(index=False)):
            label = str(rec.label)
            src = lookup.get((label, rec.source_file))
            if src is None:
                raise SystemExit(f"Không tìm thấy ảnh gốc cho {(label, rec.source_file)}")
            if label == "nothing":
                box, clipped = None, False
            else:
                box, clipped = landmark_box(pts[i])
                if box is None:
                    raise SystemExit(f"Hộp rỗng: {(label, rec.source_file)}")
            problems["clipped"] += clipped
            ext = Path(src["source_path"]).suffix.lower() or ".jpg"
            rows.append(dict(
                sample_id=src["sample_id"], split=split, label=label, class_id=CLASSES.index(label),
                member=rec.member if isinstance(rec.member, str) else "", source_file=rec.source_file,
                original_path=src["original_path"], image=f"images/{split}/{src['sample_id']}{ext}",
                label_file=f"labels/{split}/{src['sample_id']}.txt", source_sha256=src["sha256"],
                box="" if box is None else " ".join(f"{v:.6f}" for v in box), box_clipped=clipped,
            ))

    ids = collections.Counter(r["sample_id"] for r in rows)
    if (dup := [k for k, v in ids.items() if v > 1]):
        raise SystemExit(f"{len(dup)} ảnh nằm ở nhiều tập, ví dụ {dup[:3]}")

    samples = pd.DataFrame(rows)
    by_class = samples.pivot_table(index="label", columns="split", values="sample_id", aggfunc="count", fill_value=0)
    by_member = samples[samples.member != ""].pivot_table(index="member", columns="split", values="sample_id", aggfunc="count", fill_value=0)
    counts = samples.split.value_counts().reindex(SPLITS).to_dict()
    print("Số ảnh:", counts, "| hộp bị cắt mép:", problems["clipped"])
    print(by_class[list(SPLITS)].T.to_string())
    print(by_member[list(SPLITS)].to_string())
    if args.dry_run:
        return

    if out.exists():
        raise SystemExit(f"{out} đã tồn tại; xóa hoặc đổi --out để tránh ghi đè")
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    for n, r in enumerate(rows, 1):
        shutil.copy2(ROOT / r["original_path"], out / r["image"])
        text = f"{r['class_id']} {r['box']}\n" if r["box"] else ""
        (out / r["label_file"]).write_text(text, encoding="utf-8")
        if n % 5000 == 0:
            print(f"  đã chép {n}/{len(rows)}")

    (out / "data.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)), encoding="utf-8")
    samples.to_csv(out / "samples.csv", index=False)
    summary = dict(
        name="YOLOv11n Auto V3 (team 50/30/20)",
        split_source=dict(repo="Khai810/staticsl", commit="318bbcef3", path="data/hybrid_manifest",
                          files={s: sha256(team_dir / f"{s}.csv") for s in SPLITS},
                          method="create_manifest_5_3_2.py: Kaggle stratified by label; webcam per member x label 50/30/20, seed 42"),
        box_rule=f"min/max of 21 team MediaPipe landmarks, padded {PADDING:.0%} per side, clipped to image",
        nothing_rule="empty label file (background); no detection = nothing at evaluation",
        counts=counts, boxes_clipped=int(problems["clipped"]),
        per_class={c: {s: int(by_class.loc[c, s]) for s in SPLITS} for c in CLASSES},
        per_member={m: {s: int(by_member.loc[m, s]) for s in SPLITS} for m in by_member.index},
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Xong:", out)


if __name__ == "__main__":
    main()
