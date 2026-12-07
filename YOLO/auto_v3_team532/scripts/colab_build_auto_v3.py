"""Dựng dataset Auto V3 trên Colab từ repo nhóm (data/raw) + samples.csv.gz.
python colab_build_auto_v3.py --repo /content/staticsl --samples samples.csv.gz --summary summary.json --out /content/asl_yolo11n_team532_auto_v3
"""
import argparse, hashlib, json, shutil
from pathlib import Path
import pandas as pd

CLASSES = [*"ABCDEFGHIJKLMNOPQRSTUVWXYZ", "del", "nothing", "space"]
ap = argparse.ArgumentParser()
for a in ("--repo", "--samples", "--summary", "--out"): ap.add_argument(a, required=True)
args = ap.parse_args()
repo, out = Path(args.repo), Path(args.out)
s = pd.read_csv(args.samples, keep_default_na=False)
bad = []
for split in ("train", "val", "test"):
    (out / "images" / split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / split).mkdir(parents=True, exist_ok=True)
for i, r in enumerate(s.itertuples(index=False), 1):
    src = repo / r.repo_path
    data = src.read_bytes()
    if hashlib.sha256(data).hexdigest() != r.source_sha256:
        bad.append(r.repo_path); continue
    (out / r.image).write_bytes(data)
    (out / r.label_file).write_text(f"{r.class_id} {r.box}\n" if r.box else "")
    if i % 10000 == 0: print(f"{i}/{len(s)}")
if bad:
    raise SystemExit(f"{len(bad)} ảnh sai sha256, ví dụ {bad[:3]}")
s.drop(columns=["repo_path"]).to_csv(out / "samples.csv", index=False)
shutil.copy(args.summary, out / "summary.json")
(out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                               + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
print("Xong:", s.split.value_counts().to_dict())
