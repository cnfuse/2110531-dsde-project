"""Run a COCO YOLO model over all clean images and keep every box (idempotent, resumable).

Unlike infer.py (counts only), this stores box geometry so later steps can reason about
position: road-area masks, pedestrians on the road, static false positives.
No crops are stored and nothing identifies a person or a plate.

Output: data/interim/boxes_<model>.parquet
  rel_path, camera_id, timestamp, cls (COCO name), conf, x1, y1, x2, y2 (normalised 0-1)
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd

from src.config import ROOT, path
from src.vision.infer import _device

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def run(weights: str, out_file: Path, rel_paths: list[str] | None = None, conf: float = 0.25,
        imgsz: int = 640, batch: int = 16, chunk: int = 2000) -> pd.DataFrame:
    from ultralytics import YOLO

    out_file.parent.mkdir(parents=True, exist_ok=True)
    images = pd.read_parquet(path("processed") / "images_clean.parquet")
    if rel_paths is not None:
        images = images[images["rel_path"].isin(rel_paths)]
    done_paths = set(pd.read_parquet(out_file, columns=["rel_path"])["rel_path"]) if out_file.exists() else set()
    # images with zero boxes leave no row, so track processed images separately
    seen_file = out_file.with_suffix(".seen.txt")
    if seen_file.exists():
        done_paths |= set(seen_file.read_text().splitlines())
    todo = images[~images["rel_path"].isin(done_paths)]
    print(f"{len(images) - len(todo)} done, {len(todo)} to go")

    model = YOLO(weights)
    device = _device()
    frames = [pd.read_parquet(out_file)] if out_file.exists() else []
    for start in range(0, len(todo), chunk):
        part = todo.iloc[start:start + chunk]
        arrays = [cv2.imread(str(ROOT / p)) for p in part["rel_path"]]
        rows = []
        for i in range(0, len(arrays), batch):
            results = model.predict(arrays[i:i + batch], imgsz=imgsz, conf=conf, classes=list(COCO),
                                    device=device, verbose=False)
            for img, res in zip(part.iloc[i:i + batch].itertuples(), results):
                for c, p, (x1, y1, x2, y2) in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(),
                                                  res.boxes.xyxyn.tolist()):
                    rows.append((img.rel_path, img.camera_id, img.timestamp, COCO[int(c)], p, x1, y1, x2, y2))
        frames.append(pd.DataFrame(rows, columns=["rel_path", "camera_id", "timestamp", "cls", "conf",
                                                  "x1", "y1", "x2", "y2"]))
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(out_file, index=False)  # checkpoint every chunk
        frames = [out]
        with open(seen_file, "a") as f:
            f.write("\n".join(part["rel_path"]) + "\n")
        print(f"  {start + len(part)}/{len(todo)}")
    return frames[0] if frames else pd.DataFrame()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(path("models") / "yolo11s.pt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--conf", type=float, default=0.25)
    a = ap.parse_args()
    out = Path(a.out) if a.out else path("interim") / f"boxes_{Path(a.weights).stem}.parquet"
    run(a.weights, out, conf=a.conf)
