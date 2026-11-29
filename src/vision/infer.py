"""Run a YOLO model over all clean images -> per-image vehicle counts (idempotent, resumable).

Used both on Colab (fine-tuned model, GPU) and locally (COCO baseline, MPS).
Only box counts/areas are stored; no crops, no plate reading.

Output columns: camera_id, timestamp, n_car, n_motorcycle, n_bus, n_truck, n_total, pcu,
occupancy (sum of box areas / image area), mean_conf, model
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
import torch

from src.config import ROOT, load_config, path, resolve


def _device() -> str:
    if torch.cuda.is_available():
        return "0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def run(weights: str, out_file: Path, coco: bool, batch: int = 64, chunk: int = 2000) -> pd.DataFrame:
    from ultralytics import YOLO

    cfg = load_config()["vision"]
    classes = cfg["classes"]
    pcu = cfg["pcu"]
    # COCO models use ids 2/3/5/7; fine-tuned models use 0..3 in `classes` order
    id_to_name = dict(zip(cfg["coco_ids"], classes)) if coco else dict(enumerate(classes))

    images = pd.read_parquet(path("processed") / "images_clean.parquet")
    done = pd.read_parquet(out_file) if out_file.exists() else pd.DataFrame(columns=["rel_path"])
    todo = images[~images["rel_path"].isin(done["rel_path"])]
    print(f"{len(done)} done, {len(todo)} to go")

    model = YOLO(weights)
    device = _device()
    for start in range(0, len(todo), chunk):
        part = todo.iloc[start:start + chunk]
        rows = []
        # decode ourselves: passing file paths to ultralytics is ~6x slower here
        arrays = [cv2.imread(str(ROOT / p)) for p in part["rel_path"]]
        results = [r for i in range(0, len(arrays), batch)
                   for r in model.predict(arrays[i:i + batch], imgsz=cfg["img_size"], conf=cfg["conf_threshold"],
                                          classes=list(id_to_name), device=device, verbose=False)]
        for (_, img), res in zip(part.iterrows(), results):
            names = [id_to_name[int(c)] for c in res.boxes.cls.tolist()]
            h, w = res.orig_shape
            row = {"rel_path": img["rel_path"], "camera_id": img["camera_id"], "timestamp": img["timestamp"]}
            for c in classes:
                row[f"n_{c}"] = names.count(c)
            row["n_total"] = len(names)
            row["pcu"] = sum(pcu[n] for n in names)
            row["occupancy"] = float(res.boxes.xywh[:, 2:].prod(1).sum()) / (w * h) if names else 0.0
            row["mean_conf"] = float(res.boxes.conf.mean()) if names else float("nan")
            row["model"] = Path(weights).stem
            rows.append(row)
        done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
        done.to_parquet(out_file, index=False)  # checkpoint every chunk
        print(f"  {len(done)}/{len(images)}")
    return done


if __name__ == "__main__":
    cfg = load_config()["vision"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(path("models") / "best.pt"))
    ap.add_argument("--coco", action="store_true", help="weights are a COCO-pretrained model (baseline)")
    ap.add_argument("--out", default=cfg["detections_file"])
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    run(a.weights, resolve(a.out), a.coco, a.batch)
