"""Scan data/raw/images and build the camera + image tables (idempotent).

Outputs:
  data/processed/cameras.parquet        one row per camera (from cctv_info.csv)
  data/interim/image_inventory.parquet  every file with quality flags
  data/processed/images_clean.parquet   only usable images

An image is unusable if it is not a real JPEG (offline cameras save a blank PNG),
is almost uniform (grey/white frame), or is byte-identical to the previous frame
of the same camera (frozen feed).
"""
import hashlib
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.config import ROOT, load_config, path

NAME_RE = re.compile(r"^(\d+)_.*_(\d{8})_(\d{6})\.jpg$")
BLANK_STD = 3.0  # grayscale std below this = uniform frame


def load_cameras() -> pd.DataFrame:
    cfg = load_config()
    df = pd.read_csv(path("download") / cfg["source"]["camera_info"], dtype={"camera_id": int})
    df = df.drop(columns=["ip_address"])  # internal network address, not needed
    return df


def _scan_file(f: Path) -> dict:
    data = f.read_bytes()
    row = {
        "file_size": len(data),
        "is_jpeg": data[:3] == b"\xff\xd8\xff",
        "md5": hashlib.md5(data).hexdigest(),
        "brightness": np.nan,
        "contrast": np.nan,
    }
    try:
        with Image.open(f) as im:
            g = np.asarray(im.convert("L"), dtype=np.float32)
        row["brightness"] = float(g.mean())
        row["contrast"] = float(g.std())
        row["width"], row["height"] = g.shape[1], g.shape[0]
    except Exception:
        pass
    return row


def build_inventory() -> pd.DataFrame:
    rows = []
    for f in sorted(path("images").glob("*/*.jpg")):
        m = NAME_RE.match(f.name)
        if not m:
            continue
        ts = datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")
        rows.append({"camera_id": int(m.group(1)), "timestamp": ts,
                     "rel_path": str(f.relative_to(ROOT)), **_scan_file(f)})
    df = pd.DataFrame(rows).sort_values(["camera_id", "timestamp"]).reset_index(drop=True)

    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.day_of_week  # 0 = Monday
    df["is_weekend"] = df["weekday"] >= 5
    # Bangkok late Aug: sunrise ~06:00, sunset ~18:30
    minutes = df["hour"] * 60 + df["timestamp"].dt.minute
    df["light"] = np.select([minutes < 6 * 60 + 15, minutes < 18 * 60 + 30, minutes < 19 * 60],
                            ["dawn", "day", "dusk"], "night")

    df["is_blank"] = df["contrast"].fillna(0) < BLANK_STD
    df["is_frozen"] = df["md5"].eq(df.groupby("camera_id")["md5"].shift())
    df["is_valid"] = df["is_jpeg"] & ~df["is_blank"] & ~df["is_frozen"]
    return df


def main() -> None:
    cameras = load_cameras()
    cameras.to_parquet(path("processed") / "cameras.parquet", index=False)

    inv = build_inventory()
    inv.to_parquet(path("interim") / "image_inventory.parquet", index=False)
    clean = inv[inv["is_valid"]].drop(columns=["md5", "is_jpeg", "is_blank", "is_frozen", "is_valid"])
    clean.to_parquet(path("processed") / "images_clean.parquet", index=False)

    print(f"cameras: {len(cameras)}  images: {len(inv)}  valid: {len(clean)}")
    print(inv[["is_jpeg", "is_blank", "is_frozen"]].agg(lambda s: int((~s).sum()) if s.name == "is_jpeg" else int(s.sum())))


if __name__ == "__main__":
    main()
