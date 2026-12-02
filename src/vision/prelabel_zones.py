"""Starting polygons for hand-drawing road zones in LabelMe (one JSON per camera background).

Pre-fills what we already know so the annotator only corrects it:
  road                 hull of where vehicle boxes stand over the whole week (road_masks)
  crosswalk / box_junction   copied from annotations/road_zones.json
  lane_1..n, shoulder  SEED cameras: hand-drawn in the slide mock-up; others: lanes guessed from
                       the painted lines (src.vision.auto_lanes), clipped to the file's road polygons

Never overwrites an existing JSON (that would discard manual edits) unless --force. Existing files
that have no lane_* shape yet only get guessed lanes appended, using the road polygons as drawn.
Pick cameras with --cam-min/--cam-max or --district; the script prints the LabelMe command that
opens just those cameras (data/interim/label_queue).
Then convert back with `python -m src.vision.labelme_to_zones`.
"""
import argparse
import json

from importlib.metadata import PackageNotFoundError, version

import cv2
import numpy as np
import pandas as pd

from shapely.geometry import Polygon

from src.analysis.pedestrians_on_road import road_masks
from src.config import ROOT, path
from src.vision.auto_lanes import auto_lanes

OUT = ROOT / "annotations" / "labelme"
ZONES = ROOT / "annotations" / "road_zones.json"
try:  # only stamped into the JSON; the GUI itself is not needed to run this
    LABELME_VERSION = version("labelme")
except PackageNotFoundError:
    LABELME_VERSION = "6.3.1"
LABELS = ["road"] + [f"lane_{i}" for i in range(1, 9)] + ["shoulder", "sidewalk", "crosswalk", "box_junction"]

# camera 68: lanes left->right as boundary lines through two points (normalised x, y)
_B68 = [((0.20, 0.38), (0.00, 0.50)), ((0.31, 0.43), (0.03, 0.62)), ((0.44, 0.46), (0.08, 0.79)),
        ((0.56, 0.53), (0.19, 1.00)), ((0.71, 0.52), (0.55, 1.00)), ((0.90, 0.40), (0.84, 1.00))]


def _x(bd, y):
    (xa, ya), (xb, yb) = bd
    return xa + (y - ya) * (xb - xa) / (yb - ya)


def _lanes(bounds, y_top=0.24, y_bot=1.0):
    clip = lambda x: min(max(x, 0.0), 1.0)
    return [[(clip(_x(l, y_top)), y_top), (clip(_x(r, y_top)), y_top), (clip(_x(r, y_bot)), y_bot),
             (clip(_x(l, y_bot)), y_bot)] for l, r in zip(bounds, bounds[1:])]


SEED = {68: {f"lane_{i + 1}": [p] for i, p in enumerate(_lanes(_B68))}
        | {"shoulder": [[(0.86, 0.40), (0.93, 0.40), (0.93, 1.0), (0.81, 1.0)]]}}


def road_polygon(mask: np.ndarray) -> list:
    """largest blob of the GRID x GRID road mask -> its convex hull in normalised coords.
    The hull fills the notches left where near-field vehicles are cut by the frame edge; it may
    spill onto a footpath on curved roads, which is cheaper to drag back than to redraw."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return []
    c = cv2.convexHull(max(cnts, key=cv2.contourArea))[:, 0, :]
    g = mask.shape[0]
    # cell corners -> edges of the cell, so the polygon covers the whole cell
    return [((x + 0.5) / g, (y + 0.5) / g) for x, y in c]


QUEUE = ROOT / "data" / "interim" / "label_queue"  # symlinks to the backgrounds to open in LabelMe


def _shape(label: str, points) -> dict:
    return {"label": label, "points": [[float(x), float(y)] for x, y in points], "group_id": None,
            "description": "", "shape_type": "polygon", "flags": {}, "mask": None}


def add_lanes(out, bg) -> int:
    """append guessed lanes to a LabelMe file that has none; returns how many were added."""
    d = json.loads(out.read_text())
    if any(s["label"].startswith("lane_") for s in d["shapes"]):
        return 0
    roads = [Polygon(s["points"]).buffer(0) for s in d["shapes"] if s["label"] == "road" and len(s["points"]) >= 3]
    lanes = auto_lanes(cv2.imread(str(bg)), roads)
    d["shapes"] += [_shape(f"lane_{i + 1}", g.exterior.coords[:-1]) for i, g in enumerate(lanes)]
    out.write_text(json.dumps(d, ensure_ascii=False, indent=1))
    return len(lanes)


def district_cams(district: str) -> list[int]:
    d = pd.read_csv(ROOT / "annotations" / "camera_districts.csv", encoding="utf-8-sig")
    return sorted(d.loc[d.district == district, "camera_id"].astype(int))


def main(cams: list[int], force: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (ROOT / "annotations" / "labelme_labels.txt").write_text("\n".join(LABELS) + "\n")
    zones = json.loads(ZONES.read_text())
    boxes = pd.read_parquet(path("interim") / "boxes_yolo11s.parquet")
    boxes = boxes[boxes.camera_id.isin(cams)]
    masks = road_masks(boxes, erode=0)
    bg_dir = path("interim") / "backgrounds"
    n_new = 0
    for cam in sorted(boxes.camera_id.unique()):
        bg, out = bg_dir / f"{cam}.jpg", OUT / f"{cam}.json"
        if not bg.exists() or (out.exists() and not force):
            continue
        h, w = cv2.imread(str(bg)).shape[:2]
        polys = {"road": [road_polygon(masks[cam])] if cam in masks else []}
        for kind in ("crosswalk", "box_junction"):
            polys[kind] = zones[kind].get(str(cam), [])
        polys |= SEED.get(cam, {})
        shapes = [_shape(label, [(x * w, y * h) for x, y in p])
                  for label, ps in polys.items() for p in ps if len(p) >= 3]
        out.write_text(json.dumps({
            "version": LABELME_VERSION, "flags": {}, "shapes": shapes,
            "imagePath": "../../" + bg.relative_to(ROOT).as_posix(),  # relative to annotations/labelme/
            "imageData": None, "imageHeight": h, "imageWidth": w}, ensure_ascii=False, indent=1))
        n_new += 1
    print(f"wrote {n_new} LabelMe files -> {OUT.relative_to(ROOT)}")
    for cam in cams:
        bg, out = bg_dir / f"{cam}.jpg", OUT / f"{cam}.json"
        if bg.exists() and out.exists():
            n = add_lanes(out, bg)
            if n:
                print(f"  camera {cam}: added {n} guessed lanes")
    # LabelMe opens a whole folder, so stage just these cameras' backgrounds in their own one
    QUEUE.mkdir(parents=True, exist_ok=True)
    for f in QUEUE.glob("*.jpg"):
        f.unlink()
    for cam in cams:
        if (bg_dir / f"{cam}.jpg").exists():
            (QUEUE / f"{cam}.jpg").symlink_to(bg_dir / f"{cam}.jpg")
    print(f"open: labelme {QUEUE.relative_to(ROOT)} --output {OUT.relative_to(ROOT)} "
          f"--labels annotations/labelme_labels.txt   ({len(list(QUEUE.glob('*.jpg')))} images)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam-min", type=int, default=11)
    ap.add_argument("--cam-max", type=int, default=186)
    ap.add_argument("--district", help="only cameras of this district (annotations/camera_districts.csv), e.g. ปทุมวัน")
    ap.add_argument("--force", action="store_true", help="overwrite existing (manually edited) files")
    a = ap.parse_args()
    cams = district_cams(a.district) if a.district else list(range(a.cam_min, a.cam_max + 1))
    main(cams, a.force)
