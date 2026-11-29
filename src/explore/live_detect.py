"""Probe — run the current detector on the live frames (src.explore.live_cctv) and compare with the course data.

Gives night-hour counts the dataset never had (21–06) and a first look at season shift (Aug → Nov).
Detector = models/best.pt when the fine-tuned model is present, else the COCO baseline.
Output: data/interim/explore/live_detections.parquet (counts only, no crops).
"""
import json

import cv2
import pandas as pd

from src.config import ROOT, load_config, path, resolve
from src.vision.infer import _device

LIVE = resolve("data/raw/live")


def detect() -> pd.DataFrame:
    from ultralytics import YOLO
    cfg = load_config()["vision"]
    best = path("models") / "best.pt"
    coco = not best.exists()
    weights = str(path("models") / cfg["base_model"]) if coco else str(best)
    id_to_name = dict(zip(cfg["coco_ids"], cfg["classes"])) if coco else dict(enumerate(cfg["classes"]))
    out = path("interim") / "explore" / "live_detections.parquet"
    done = pd.read_parquet(out) if out.exists() else pd.DataFrame(columns=["file"])
    files = [f for f in sorted(LIVE.glob("*/*.jpg")) if f.name not in set(done.file)]
    if not files:
        return done
    model = YOLO(weights)
    rows = []
    for i in range(0, len(files), 16):
        part = files[i:i + 16]
        res = model.predict([cv2.imread(str(f)) for f in part], imgsz=cfg["img_size"], conf=cfg["conf_threshold"],
                            classes=list(id_to_name), device=_device(), verbose=False)
        for f, r in zip(part, res):
            names = [id_to_name[int(c)] for c in r.boxes.cls.tolist()]
            row = {"file": f.name, "camera_id": int(f.parent.name),
                   "timestamp": pd.to_datetime(f.stem.split("_", 1)[1], format="%Y%m%d_%H%M%S"),
                   "model": "coco" if coco else "finetuned"}
            for c in cfg["classes"]:
                row[f"n_{c}"] = names.count(c)
            row["n_total"] = len(names)
            row["pcu"] = sum(cfg["pcu"][n] for n in names)
            rows.append(row)
    done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True) if len(done) else pd.DataFrame(rows)
    done.to_parquet(out, index=False)
    return done


if __name__ == "__main__":
    live = detect()
    live["hour"] = live.timestamp.dt.hour
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    wd = ch[~ch.is_weekend]
    ref = wd.groupby(["camera_id", "hour"]).pcu.mean().unstack()
    live_h = live.groupby("hour").agg(frames=("pcu", "size"), cams=("camera_id", "nunique"), pcu=("pcu", "mean"))
    cams = live.camera_id.unique()
    res = {"frames": len(live), "cameras": len(cams), "by_hour_live": live_h.round(2).to_dict("index"),
           "dataset_same_cams_pcu": {h: round(ref.loc[ref.index.isin(cams), h].mean(), 2) for h in [6, 8, 12, 17, 20]}}
    print(json.dumps(res, indent=1, default=str))
