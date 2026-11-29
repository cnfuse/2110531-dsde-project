"""Extract cctv_images.zip -> data/raw/images/<camera_id>/<file>.jpg (idempotent).

Some zip entries lack the UTF-8 flag, so their Thai names are recovered from the raw bytes.
Entries with unsafe paths (absolute or '..') are skipped.
"""
import shutil
import zipfile
from pathlib import PurePosixPath

from src.config import load_config, path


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


def extract_images() -> dict:
    cfg = load_config()
    zip_path = path("download") / cfg["source"]["images_zip"]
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
    print(extract_images())
