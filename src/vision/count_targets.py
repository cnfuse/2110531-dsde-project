"""Count car / motorcycle / bus / pedestrian per image for the target cameras (dsde.target_cameras).

    python -m src.vision.count_targets            # resumable: one checkpoint parquet per camera
    python -m src.vision.count_targets --overlay 3   # also write 3 overlay jpgs/camera for eyeballing

Vehicles : fine-tuned DSDE model models/dsde_best.pt (+ count threshold/imgsz from dsde_best.json)
Pedestrian: the Kaggle set has no person labels and we do not draw new ones, so a COCO-pretrained
            model (dsde.person_model) detects `person`; a person is a *rider* and dropped when enough of
            its box lies inside a motorcycle box stretched upwards (motorcycles from both models).
Output   : data/processed/counts_target_cams.parquet (counts) + data/interim/boxes_dsde/<cam>.parquet
           (box coords only; no crops, plates are never read).
Overlays go to data/interim/count_overlays/ — they contain people: never commit or publish them.
"""
import argparse
import json
import re
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

from src.config import load_config, path, resolve

COCO_PERSON, COCO_MOTO = 0, 3
TS = re.compile(r"_(\d{8})_(\d{6})\.jpg$")


def read(p) -> np.ndarray | None:
    """Decode with imdecode (cv2.imread fails on Thai paths on Windows); None for blank/PNG frames."""
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size < 5000 or buf[:2].tobytes() != b"\xff\xd8":  # offline-camera frames are white PNGs
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def riders(person: np.ndarray, motos: np.ndarray, frac: float) -> np.ndarray:
    """Boolean mask over person boxes: True = sits on a motorcycle."""
    if len(person) == 0 or len(motos) == 0:
        return np.zeros(len(person), bool)
    m = motos.copy()
    m[:, 1] -= 0.8 * (m[:, 3] - m[:, 1])  # rider's torso/head sticks out above the bike box
    ix1 = np.maximum(person[:, None, 0], m[None, :, 0])
    iy1 = np.maximum(person[:, None, 1], m[None, :, 1])
    ix2 = np.minimum(person[:, None, 2], m[None, :, 2])
    iy2 = np.minimum(person[:, None, 3], m[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (person[:, 2] - person[:, 0]) * (person[:, 3] - person[:, 1])
    return (inter / np.maximum(area[:, None], 1e-6)).max(1) >= frac


def main(overlay: int, batch: int = 32) -> pd.DataFrame:
    from ultralytics import YOLO

    c = load_config()["dsde"]
    meta = json.loads((resolve("models") / "dsde_best.json").read_text())
    names = meta["classes"]
    veh = YOLO(str(resolve("models") / "dsde_best.pt"))
    ped = YOLO(c["person_model"])
    ck = path("interim") / "counts_dsde"
    ck.mkdir(exist_ok=True)
    bx_dir = path("interim") / "boxes_dsde"   # every kept box (normalised xyxy) for zone checks
    bx_dir.mkdir(exist_ok=True)
    ov = path("interim") / "count_overlays"
    stamp = f"{meta['run']}|{meta['count_conf']}|{c['person_model']}|{c['person_conf']}|{c['rider_overlap']}"

    for cam in map(str, c["target_cameras"]):
        out, bout = ck / f"{cam}.parquet", bx_dir / f"{cam}.parquet"
        if out.exists() and bout.exists() and pd.read_parquet(out, columns=["model"]).model.iloc[0] == stamp:
            continue
        files = sorted((path("images") / cam).glob("*.jpg"))
        rows, boxes, n_ov = [], [], 0
        for i in range(0, len(files), batch):
            chunk = [(f, read(f)) for f in files[i:i + batch]]
            for f, _ in (x for x in chunk if x[1] is None):
                rows.append({"camera_id": cam, "file": f.name, "valid": False})
            chunk = [x for x in chunk if x[1] is not None]
            if not chunk:
                continue
            imgs = [im for _, im in chunk]
            rv = veh.predict(imgs, imgsz=meta["imgsz"], conf=meta["count_conf"], verbose=False,
                                 device=0, half=True)
            rp = ped.predict(imgs, conf=c["person_conf"], classes=[COCO_PERSON, COCO_MOTO], verbose=False,
                                 device=0, half=True)  # FP16: 13x faster than FP32 on the 3060
            for (f, im), a, b in zip(chunk, rv, rp):
                vc, vb = a.boxes.cls.cpu().numpy().astype(int), a.boxes.xyxy.cpu().numpy()
                pc, pb = b.boxes.cls.cpu().numpy().astype(int), b.boxes.xyxy.cpu().numpy()
                person = pb[pc == COCO_PERSON]
                motos = np.vstack([vb[vc == names.index("motorcycle")], pb[pc == COCO_MOTO]])
                rider = riders(person, motos, c["rider_overlap"])
                cnt = np.bincount(vc, minlength=len(names))
                h, w = im.shape[:2]
                for kind, bb, cf in [*((names[k], x, q) for k, x, q in zip(vc, vb, a.boxes.conf.cpu().numpy())),
                                     *(("rider" if r else "pedestrian", x, q) for r, x, q in
                                       zip(rider, person, b.boxes.conf.cpu().numpy()[pc == COCO_PERSON]))]:
                    boxes.append({"file": f.name, "kind": kind, "conf": round(float(cf), 3),
                                  "x1": bb[0] / w, "y1": bb[1] / h, "x2": bb[2] / w, "y2": bb[3] / h})
                d, t = TS.search(f.name).groups()
                rows.append({"camera_id": cam, "file": f.name, "valid": True,
                             "timestamp": datetime.strptime(d + t, "%Y%m%d%H%M%S"),
                             **{f"n_{n}": int(cnt[k]) for k, n in enumerate(names)},
                             "n_pedestrian": int((~rider).sum()), "n_rider": int(rider.sum())})
                if n_ov < overlay and len(person) and i % (batch * 6) == 0:
                    ov.mkdir(exist_ok=True)
                    img = im.copy()
                    colors = [(0, 200, 0), (0, 165, 255), (255, 0, 0)]
                    for k, bx in zip(vc, vb.astype(int)):
                        cv2.rectangle(img, tuple(bx[:2]), tuple(bx[2:]), colors[k], 1)
                    for r, bx in zip(rider, person.astype(int)):
                        cv2.rectangle(img, tuple(bx[:2]), tuple(bx[2:]), (128, 128, 128) if r else (0, 0, 255), 1)
                    cv2.imencode(".jpg", img)[1].tofile(str(ov / f"{cam}_{f.stem[-15:]}.jpg"))
                    n_ov += 1
        pd.DataFrame(boxes, columns=["file", "kind", "conf", "x1", "y1", "x2", "y2"]).to_parquet(bout, index=False)
        pd.DataFrame(rows).assign(model=stamp).to_parquet(out, index=False)
        print(f"cam {cam}: {len(files)} files", flush=True)

    df = pd.concat([pd.read_parquet(p) for p in sorted(ck.glob("*.parquet"))
                    if p.stem in set(map(str, c["target_cameras"]))], ignore_index=True)
    df.to_parquet(path("processed") / "counts_target_cams.parquet", index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", type=int, default=0)
    df = main(ap.parse_args().overlay)
    v = df[df.valid]
    print(v.groupby("camera_id")[[c for c in v if c.startswith("n_")]].mean().round(2).to_string())
