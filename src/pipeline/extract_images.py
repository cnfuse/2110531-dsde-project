"""Extract cctv_images.zip -> data/raw/images/<camera_id>/<file>.jpg (idempotent).

Some zip entries lack the UTF-8 flag, so their Thai names are recovered from the raw bytes.
Entries with unsafe paths (absolute or '..') are skipped.
"""
import argparse
import shutil
import zipfile
from pathlib import PurePosixPath

from src.config import ROOT, load_config, path


def _decode_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    raw = info.filename.encode("cp437")
    for enc in ("utf-8", "cp874"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return info.filename


def extract_images(cameras: set[str] | None = None) -> dict:
    """cameras: only extract these camera_id folders (None = all)."""
    cfg = load_config()
    zip_path = path("download") / cfg["source"]["images_zip"]
    if not zip_path.exists():  # some machines keep the zip directly in data/
        zip_path = ROOT / "data" / cfg["source"]["images_zip"]
    out_dir = path("images")
    stats = {"extracted": 0, "skipped_existing": 0, "skipped_unsafe": 0}

    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            parts = PurePosixPath(_decode_name(info)).parts
            if parts and parts[0] == "cctv_images":
                parts = parts[1:]
            if not parts or any(p in ("..", "") for p in parts) or parts[0].startswith("/"):
                stats["skipped_unsafe"] += 1
                continue
            if cameras is not None and parts[0] not in cameras:
                continue
            dest = out_dir.joinpath(*parts)
            if dest.exists() and dest.stat().st_size == info.file_size:
                stats["skipped_existing"] += 1
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            stats["extracted"] += 1
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cameras", nargs="*", help="camera ids to extract (default: all)")
    ap.add_argument("--dsde-targets", action="store_true", help="use dsde.target_cameras from config")
    a = ap.parse_args()
    cams = set(a.cameras) if a.cameras else None
    if a.dsde_targets:
        cams = {str(c) for c in cfg_targets} if (cfg_targets := load_config()["dsde"]["target_cameras"]) else None
    print(extract_images(cams))
