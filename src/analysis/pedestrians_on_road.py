"""Find people standing/walking in the roadway (not riders) on every camera.

1. Road mask per camera, learned from data: grid cells where car/bus/truck boxes touch the ground
   (bottom-centre) across the whole week, closed to fill lane gaps, then eroded so the
   kerb/footpath edge does not count as "middle of the road".
2. Person boxes whose foot point (bottom-centre) falls inside the eroded mask.
3. Drop riders/passengers: person boxes overlapping a motorcycle/bicycle box, or mostly inside a
   car/bus/truck box.
4. Optional verification of candidate images with a larger model (yolo11x): keep a candidate only if
   the big model also sees a person there and also finds no motorcycle/bicycle under them.

Outputs (gitignored, local only — frames show people, never published):
  data/interim/pedestrians/candidates.parquet
  data/interim/pedestrians/masks/<camera>.png            road-mask overlay for checking
  data/interim/pedestrians/sheets/<camera>.jpg           contact sheet of confirmed detections
"""
import argparse

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from src.config import ROOT, path

GRID = 32                      # mask resolution (GRID x GRID cells over the frame)
VEHICLES = ("car", "bus", "truck")
RIDEABLE = ("motorcycle", "bicycle")


def road_masks(boxes: pd.DataFrame, min_share: float = 0.02, erode: int = 1) -> dict[int, np.ndarray]:
    v = boxes[boxes["cls"].isin(VEHICLES)]
    masks = {}
    for cam, g in v.groupby("camera_id"):
        gx = np.clip(((g.x1 + g.x2) / 2 * GRID).astype(int), 0, GRID - 1)
        gy = np.clip((g.y2 * GRID).astype(int), 0, GRID - 1)
        heat = np.zeros((GRID, GRID))
        np.add.at(heat, (gy, gx), 1)
        road = heat >= max(3, min_share * heat.max())
        road = ndimage.binary_closing(road, iterations=2)
        road = ndimage.binary_fill_holes(road)
        road = ndimage.binary_opening(road)            # drop isolated cells (static false positives)
        masks[cam] = ndimage.binary_erosion(road, iterations=erode) if erode else road
    return masks


def _overlap(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """intersection area / area of a, for every a x b pair."""
    ix = np.clip(np.minimum(a.x2.values[:, None], b.x2.values) - np.maximum(a.x1.values[:, None], b.x1.values), 0, None)
    iy = np.clip(np.minimum(a.y2.values[:, None], b.y2.values) - np.maximum(a.y1.values[:, None], b.y1.values), 0, None)
    area = ((a.x2 - a.x1) * (a.y2 - a.y1)).values[:, None]
    return ix * iy / np.maximum(area, 1e-9)


def not_riding(persons: pd.DataFrame, others: pd.DataFrame, rider_overlap: float = 0.15,
               inside_vehicle: float = 0.5) -> pd.Series:
    keep = pd.Series(True, index=persons.index)
    for rel, p in persons.groupby("rel_path"):
        o = others[others["rel_path"] == rel]
        if o.empty:
            continue
        ride = o[o["cls"].isin(RIDEABLE)]
        veh = o[o["cls"].isin(VEHICLES)]
        bad = np.zeros(len(p), bool)
        if len(ride):
            bad |= (_overlap(p, ride) > rider_overlap).any(1)
        if len(veh):
            bad |= (_overlap(p, veh) > inside_vehicle).any(1)
        keep.loc[p.index] = ~bad
    return keep


def find_candidates(boxes: pd.DataFrame, masks: dict, min_conf: float = 0.35) -> pd.DataFrame:
    p = boxes[(boxes["cls"] == "person") & (boxes["conf"] >= min_conf)].copy()
    fx = np.clip(((p.x1 + p.x2) / 2 * GRID).astype(int), 0, GRID - 1)
    fy = np.clip((p.y2 * GRID).astype(int), 0, GRID - 1)
    p["on_road"] = [bool(masks.get(c, np.zeros((GRID, GRID), bool))[y, x])
                    for c, y, x in zip(p.camera_id, fy, fx)]
    p = p[p["on_road"]]
    others = boxes[boxes["rel_path"].isin(p["rel_path"]) & boxes["cls"].isin(VEHICLES + RIDEABLE)]
    p = p[not_riding(p, others)]
    return p


def verify(cands: pd.DataFrame, weights: str, imgsz: int = 640) -> pd.DataFrame:
    """Re-detect candidate images with a larger model; keep persons it confirms and that are not riders."""
    from src.vision.detect_boxes import run
    out = path("interim") / "pedestrians" / f"verify_{weights.split('/')[-1].replace('.pt', '')}.parquet"
    big = run(weights, out, rel_paths=sorted(cands["rel_path"].unique()), conf=0.2, imgsz=imgsz)
    bp = big[big["cls"] == "person"]
    keep = []
    for rel, c in cands.groupby("rel_path"):
        b = bp[bp["rel_path"] == rel]
        if b.empty:
            continue
        confirmed = (_overlap(c, b) > 0.4).any(1)
        c = c[confirmed]
        if c.empty:
            continue
        others = big[(big["rel_path"] == rel) & big["cls"].isin(VEHICLES + RIDEABLE)]
        keep.append(c[not_riding(c, others).values])
    return pd.concat(keep) if keep else cands.iloc[:0]


def draw_masks(masks: dict, boxes: pd.DataFrame, out_dir) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sample = boxes.groupby("camera_id")["rel_path"].first()
    for cam, m in masks.items():
        im = cv2.imread(str(ROOT / sample[cam]))
        h, w = im.shape[:2]
        mk = cv2.resize(m.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = im.copy()
        overlay[mk > 0] = (0.5 * overlay[mk > 0] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
        cv2.imwrite(str(out_dir / f"{cam}.png"), overlay)


def contact_sheets(c: pd.DataFrame, masks: dict, out_dir, per_sheet: int = 12) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for cam, g in c.groupby("camera_id"):
        tiles = []
        for rel, gg in list(g.sort_values("conf", ascending=False).groupby("rel_path", sort=False))[:per_sheet]:
            im = cv2.imread(str(ROOT / rel))
            im = cv2.resize(im, (352, 288))
            mk = cv2.resize(masks[cam].astype(np.uint8), (352, 288), interpolation=cv2.INTER_NEAREST)
            cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(im, cnts, -1, (0, 200, 0), 1)
            for r in gg.itertuples():
                cv2.rectangle(im, (int(r.x1 * 352), int(r.y1 * 288)), (int(r.x2 * 352), int(r.y2 * 288)),
                              (0, 0, 255), 2)
            ts = pd.Timestamp(gg["timestamp"].iloc[0]).strftime("%a %d %H:%M")
            cv2.putText(im, f"#{cam} {ts}", (4, 282), 0, 0.45, (0, 255, 255), 1)
            tiles.append(im)
        while len(tiles) % 4:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
        cv2.imwrite(str(out_dir / f"{cam}.jpg"), np.vstack(rows))


def main(boxes_file: str, verify_weights: str | None) -> pd.DataFrame:
    out = path("interim") / "pedestrians"
    out.mkdir(parents=True, exist_ok=True)
    boxes = pd.read_parquet(boxes_file)
    masks = road_masks(boxes)
    draw_masks(masks, boxes, out / "masks")
    c = find_candidates(boxes, masks)
    print(f"stage 1 (on road, not riding): {len(c)} persons in {c.rel_path.nunique()} images, "
          f"{c.camera_id.nunique()} cameras")
    if verify_weights:
        c = verify(c, verify_weights)
        print(f"stage 2 (confirmed by {verify_weights}): {len(c)} persons in {c.rel_path.nunique()} images, "
              f"{c.camera_id.nunique()} cameras")
    c["timestamp"] = pd.to_datetime(c["timestamp"])
    c["hour"] = c["timestamp"].dt.hour
    c.to_parquet(out / "candidates.parquet", index=False)
    contact_sheets(c, masks, out / "sheets")
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", default=str(path("interim") / "boxes_yolo11s.parquet"))
    ap.add_argument("--verify", default=str(path("models") / "yolo11x.pt"), help="'' to skip")
    a = ap.parse_args()
    c = main(a.boxes, a.verify or None)
    print(c.groupby("camera_id").agg(persons=("conf", "size"), images=("rel_path", "nunique"))
          .sort_values("images", ascending=False).head(20))
