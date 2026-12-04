"""Per-image flags from hand-drawn road zones + detected boxes, written with the counts, one CSV per camera.

    python -m src.analysis.road_flags        # needs src.vision.count_targets to have run

ped_on_road   1 = a pedestrian (riders excluded) stands on the carriageway outside any crosswalk.
              Foot point = bottom-centre of the person box; carriageway = lane polygons (gaps between them
              closed) ∪ box_junction, minus crosswalk and sidewalk; person conf >= 0.5, not cut by the frame
              edge. The coarse `road` class is NOT used. Blank when the camera has no lane polygons.
lane_crossing 1 = a car or bus straddles two lanes: its footprint centre (box centre x, 25 % of box height above the bottom) lies within
              10 % of the lane's width (at that image row) from a line shared with another lane.
              Skipped: vehicles < 7 % of frame height or where the lane is < ~20 px wide (too far to judge),
              and boxes / people cut off by the frame edge.
              Frames are ~10 min apart, so this is "straddling in this frame", not a tracked lane change.
              Each lane polygon is its own lane (labels lane_1..N are ignored; we only ask "across two lanes?").
              Blank when the camera has < 2 lane polygons.
lane_crossing_moto  same test for motorcycles (kept apart: riding on lane lines is routine in Bangkok).

Output: data/processed/counts_by_camera/<camera_id>.csv (image-level, no pixels / plates).
"""
import json

import cv2
import numpy as np
import pandas as pd

from src.config import ROOT, load_config, path

W, H = 704, 576          # raster for zone masks (normalised coords, 2x the usual 352x288)
NEAR_LINE = 0.1         # ground point within 10 % of a lane's width from the line = sitting on the line
MIN_LANE_PX = 40         # judge only where a lane is >= 40 raster px (~20 px in the 352-wide frame) wide; far away = unreliable
GAP_PX = 14              # gaps between hand-drawn lanes up to this (raster px) are closed
FOOT_UP = 0.25           # footprint centre ~ 25 % of box height above its bottom edge (works for side views too)
MIN_BOX_H = 0.07         # vehicles shorter than 7 % of the frame height are too far to judge
EDGE = 0.01              # boxes touching the frame edge are cut off -> their bottom is not the ground line
PED_CONF = 0.5           # weaker "people" on the carriageway are mostly riders whose bike was missed (night)


def masks(zones: dict, cam: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(carriageway bool mask or None, lane-id int mask or None) for one camera."""
    def fill(kinds, value=1, m=None):
        m = np.zeros((H, W), np.uint8) if m is None else m
        for k in kinds:
            for poly in zones.get(k, {}).get(cam, []):
                cv2.fillPoly(m, [np.round(np.array(poly) * [W, H]).astype(np.int32)], value)
        return m

    # every lane polygon is its own lane, whatever its lane_N label: we only ask "across two lanes?",
    # not "which lane", so duplicate / skipped numbers do not matter. The coarse `road` class is not used.
    polys = [p for k in zones if k.startswith("lane_") for p in zones[k].get(cam, [])]
    if not polys:
        return None, None
    one = lambda p: cv2.fillPoly(np.zeros((H, W), np.uint8), [np.round(np.array(p) * [W, H]).astype(np.int32)], 1)
    # hand-drawn lanes leave gaps / overlaps on the lines: give every pixel near any lane to the
    # *nearest* lane, so neighbouring lanes always share a clean boundary
    dist = np.stack([cv2.distanceTransform((one(p) == 0).astype(np.uint8), cv2.DIST_L2, 3) for p in polys])
    lanes = (dist.argmin(0) + 1).astype(np.uint8)
    lanes[dist.min(0) > GAP_PX] = 0
    road = (lanes > 0) | fill(["box_junction"]).astype(bool)
    road &= ~fill(["crosswalk", "sidewalk"]).astype(bool)
    if len(polys) < 2:
        lanes = None
    return road, lanes


def clipped(b: pd.DataFrame) -> np.ndarray:
    return ((b.x1 < EDGE) | (b.x2 > 1 - EDGE) | (b.y2 > 1 - EDGE)).to_numpy()


def straddles(b: pd.DataFrame, lanes: np.ndarray) -> np.ndarray:
    """Vehicle's ground point (bottom-centre) sits within NEAR_LINE x lane-width of a line to another lane.

    Measured in lane widths at that image row, so it scales with perspective by itself (a fixed pixel or
    box-width rule flags everything near the vanishing point, where lanes are only a few pixels wide).
    """
    out = np.zeros(len(b), bool)
    if b.empty:
        return out
    cut = clipped(b) | ((b.y2 - b.y1) < MIN_BOX_H).to_numpy()   # too small = too far to place on a lane
    gx = np.clip((((b.x1 + b.x2) / 2) * W).astype(int).to_numpy(), 0, W - 1)
    gy = np.clip(((b.y2 - FOOT_UP * (b.y2 - b.y1)) * H).astype(int).to_numpy(), 0, H - 1)
    for i, (x, y) in enumerate(zip(gx, gy)):
        lane = lanes[y, x]
        if cut[i] or lane == 0:
            continue
        row = lanes[y]
        # contiguous run of this lane around x
        left, right = x, x
        while left - 1 >= 0 and row[left - 1] == lane:
            left -= 1
        while right + 1 < W and row[right + 1] == lane:
            right += 1
        width = right - left + 1
        if width < MIN_LANE_PX:
            continue
        near = NEAR_LINE * width
        # the neighbour across the closer line must be a *different lane* (not kerb / outside / gap)
        if x - left < near and left > 0 and row[left - 1] not in (0, lane):
            out[i] = True
        elif right - x < near and right + 1 < W and row[right + 1] not in (0, lane):
            out[i] = True
    return out


def main() -> None:
    cfg = load_config()["dsde"]
    zones = json.loads((ROOT / "annotations" / "road_zones.json").read_text(encoding="utf-8"))
    counts = pd.read_parquet(path("processed") / "counts_target_cams.parquet")
    out_dir = path("processed") / "counts_by_camera"
    out_dir.mkdir(exist_ok=True)
    summary = []
    for cam in map(str, cfg["target_cameras"]):
        c = counts[counts.camera_id == cam].drop(columns=["model"]).copy()
        boxes = pd.read_parquet(path("interim") / "boxes_dsde" / f"{cam}.parquet")
        road, lanes = masks(zones, cam)

        ped = boxes[(boxes.kind == "pedestrian") & (boxes.conf >= PED_CONF)]
        ped = ped[~clipped(ped)]   # people cut by the frame edge are mostly riders whose bike is out of view
        if road is not None and len(ped):
            fx = np.clip((((ped.x1 + ped.x2) / 2) * W).astype(int), 0, W - 1)
            fy = np.clip((ped.y2 * H).astype(int) - 1, 0, H - 1)
            on_road = ped.assign(hit=road[fy, fx]).groupby("file").hit.any()
        else:
            on_road = pd.Series(dtype=bool)
        if lanes is not None:
            veh = boxes[boxes.kind.isin(["car", "bus"])]
            moto = boxes[boxes.kind == "motorcycle"]
            cross = veh.assign(hit=straddles(veh, lanes)).groupby("file").hit.any()
            cross_m = moto.assign(hit=straddles(moto, lanes)).groupby("file").hit.any()

        def flag(series, available):
            col = c.file.map(series).fillna(False).astype(int) if available else pd.Series(pd.NA, index=c.index)
            return col.where(c.valid).astype("Int64")

        c["ped_on_road"] = flag(on_road, road is not None)
        c["lane_crossing"] = flag(cross if lanes is not None else None, lanes is not None)
        c["lane_crossing_moto"] = flag(cross_m if lanes is not None else None, lanes is not None)
        c = c.sort_values("file")
        for k in [x for x in c if x.startswith("n_")]:
            c[k] = c[k].astype("Int64")
        c.to_csv(out_dir / f"{cam}.csv", index=False, encoding="utf-8-sig")
        summary.append({"camera_id": cam, "images": int(c.valid.sum()),
                        "ped_on_road_%": round(100 * c.ped_on_road.mean(), 1) if road is not None else None,
                        "lane_crossing_%": round(100 * c.lane_crossing.mean(), 1) if lanes is not None else None,
                        "lane_crossing_moto_%": round(100 * c.lane_crossing_moto.mean(), 1) if lanes is not None else None})
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
