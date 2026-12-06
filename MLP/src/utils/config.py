"""Đọc configs/config.yaml và quy đổi đường dẫn tương đối -> tuyệt đối (hỗ trợ kho data/ dùng chung ở thư mục cha)."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]          # .../staticsl/MLP
SHARED_ROOT = ROOT.parent                           # .../staticsl
CONFIG_PATH = ROOT / "configs" / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel_path):
    """Quy đổi đường dẫn tương đối; tự động trỏ sang ../data nếu dùng chung kho data ở root staticsl."""
    p = Path(rel_path)
    if p.is_absolute():
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    local_p = ROOT / p
    shared_p = SHARED_ROOT / p
    if not local_p.exists() and shared_p.exists():
        return shared_p
    if p.parts and p.parts[0] == "data" and (SHARED_ROOT / "data").exists():
        shared_p.parent.mkdir(parents=True, exist_ok=True)
        return shared_p
    local_p.parent.mkdir(parents=True, exist_ok=True)
    return local_p
