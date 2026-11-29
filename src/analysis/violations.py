"""Candidate traffic violations from per-frame YOLO boxes + hand-marked road zones.

Frames are ~10 min apart, so nothing here sees motion; each rule says what a single frame
(or a chain of frames) can and cannot show. Every candidate is for HUMAN REVIEW (contact sheets).

  pedestrian_in_road      person (not a rider/passenger) with feet inside the eroded road mask,
                          not on a crosswalk                       -> walking/standing in the roadway
  vehicle_on_crosswalk    vehicle whose lower part covers a crosswalk polygon   (stopped? check image)
  stopped_in_box_junction >= 3 vehicles inside a yellow box at once (queue inside the box)
  parked_in_lane          same vehicle (IoU + colour histogram) at the same spot on >= 3 consecutive
                          frames (>= 20 min) inside the road mask

No plate reading: boxes only. Outputs (local, gitignored): data/interim/violations/
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath

from src.analysis.pedestrians_on_road import GRID, RIDEABLE, VEHICLES, not_riding, road_masks
from src.config import ROOT, path

ZONES = ROOT / "annotations" / "road_zones.json"
LABEL_TH = {
    "pedestrian_in_road": "คนเดิน/ยืนบนผิวจราจร (ไม่ใช่ทางม้าลาย)",
    "vehicle_on_crosswalk": "รถทับทางม้าลาย",
    "stopped_in_box_junction": "หยุดรถในกรอบเหลือง (box junction)",
    "parked_in_lane": "จอดนิ่งบนผิวจราจร ≥ 20 นาที",
}


def load_zones() -> dict:
    z = json.loads(ZONES.read_text())
    return {kind: {int(c): [MplPath(np.array(p)) for p in polys] for c, polys in z[kind].items()}
            for kind in ("crosswalk", "box_junction")}


def _in_zone(paths: list, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    pts = np.c_[x, y]
    hit = np.zeros(len(pts), bool)
    for p in paths:
        hit |= p.contains_points(pts)
    return hit


def _lower_cover(paths, b: pd.DataFrame, n: int = 5) -> np.ndarray:
    """share of an n x n sample grid over the lower third of each box lying inside the zone."""
    fr = np.linspace(0.1, 0.9, n)
    xs = b.x1.values[:, None] + (b.x2 - b.x1).values[:, None] * fr
    ys = b.y2.values[:, None] - (b.y2 - b.y1).values[:, None] * fr / 3
    X = np.repeat(xs, n, 1)
    Y = np.tile(ys, (1, n))
    return _in_zone(paths, X.ravel(), Y.ravel()).reshape(len(b), -1).mean(1)


def pedestrians_in_road(boxes, masks, cw, min_conf=0.35) -> pd.DataFrame:
    p = boxes[(boxes.cls == "person") & (boxes.conf >= min_conf)].copy()
    fx = ((p.x1 + p.x2) / 2).values
    fy = p.y2.values
    gx, gy = np.clip((fx * GRID).astype(int), 0, GRID - 1), np.clip((fy * GRID).astype(int), 0, GRID - 1)
    p = p[[bool(masks[c][y, x]) if c in masks else False for c, y, x in zip(p.camera_id, gy, gx)]]
    others = boxes[boxes.rel_path.isin(p.rel_path) & boxes.cls.isin(VEHICLES + RIDEABLE)]
    p = p[not_riding(p, others)]
    on_cw = np.array([_in_zone(cw.get(c, []), np.array([(r.x1 + r.x2) / 2]), np.array([r.y2]))[0]
                      for c, r in zip(p.camera_id, p.itertuples())]) if len(p) else np.array([], bool)
    return p[~on_cw].assign(violation="pedestrian_in_road", score=lambda d: d.conf)


def _queued(b: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """another vehicle directly ahead/behind in the same lane (x-overlap) within ~1 box height."""
    out = np.zeros(len(b), bool)
    for i, r in enumerate(b.itertuples()):
        o = frame[frame.index != r.Index]
        xo = (np.minimum(o.x2, r.x2) - np.maximum(o.x1, r.x1)) / (r.x2 - r.x1)
        h = r.y2 - r.y1
        gap = np.minimum(np.abs(o.y1 - r.y2), np.abs(r.y1 - o.y2))
        out[i] = bool(((xo > 0.4) & (gap < 0.6 * h)).any())
    return out


def vehicles_on_crosswalk(boxes, cw, min_cover=0.6, near_y=0.45) -> pd.DataFrame:
    """stopped on a crosswalk: covers it AND part of a queue (single frame cannot show speed)."""
    near = {c: [p for p in ps if p.vertices[:, 1].max() > near_y] for c, ps in cw.items()}
    near = {c: ps for c, ps in near.items() if ps}
    veh = boxes[boxes.cls.isin(VEHICLES + ("motorcycle",)) & (boxes.conf >= 0.4)]
    v = veh[veh.camera_id.isin(near)]
    out = []
    for cam, g in v.groupby("camera_id"):
        cover = _lower_cover(near[cam], g)
        hit = g[cover >= min_cover].assign(score=cover[cover >= min_cover])
        if hit.empty:
            continue
        frames = veh[veh.rel_path.isin(hit.rel_path)]
        q = np.concatenate([_queued(h, frames[frames.rel_path == rel]) for rel, h in hit.groupby("rel_path", sort=False)])
        hit = pd.concat([h for _, h in hit.groupby("rel_path", sort=False)])
        out.append(hit[q])
    return pd.concat(out).assign(violation="vehicle_on_crosswalk") if out else boxes.iloc[:0]


def stopped_in_box(boxes, bj, min_vehicles=3) -> pd.DataFrame:
    v = boxes[boxes.cls.isin(VEHICLES + ("motorcycle",)) & boxes.camera_id.isin(bj) & (boxes.conf >= 0.35)].copy()
    v["inside"] = False
    for cam, g in v.groupby("camera_id"):
        v.loc[g.index, "inside"] = _in_zone(bj[cam], ((g.x1 + g.x2) / 2).values, g.y2.values)
    v = v[v.inside]
    n = v.groupby("rel_path")["inside"].transform("size")
    return v[n >= min_vehicles].assign(violation="stopped_in_box_junction", score=n[n >= min_vehicles])


def _iou(a, b):
    ix = max(0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter + 1e-9)


def _hist(rel, r):
    im = cv2.imread(str(ROOT / rel))
    h, w = im.shape[:2]
    crop = im[int(r.y1 * h):int(r.y2 * h) + 1, int(r.x1 * w):int(r.x2 * w) + 1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def parked_in_lane(boxes, masks, min_frames=3, max_gap_min=15, iou_min=0.6, hist_min=0.8,
                   static_share=0.3) -> pd.DataFrame:
    v = boxes[boxes.cls.isin(VEHICLES) & (boxes.conf >= 0.4)].copy()
    v["timestamp"] = pd.to_datetime(v["timestamp"])
    gx = np.clip(((v.x1 + v.x2) / 2 * GRID).astype(int), 0, GRID - 1)
    gy = np.clip((v.y2 * GRID).astype(int), 0, GRID - 1)
    v = v[[bool(masks[c][y, x]) if c in masks else False for c, y, x in zip(v.camera_id, gy, gx)]]
    chains_out = []
    for cam, g in v.groupby("camera_id"):
        n_frames = boxes.loc[boxes.camera_id == cam, "rel_path"].nunique()
        frames = [f for _, f in g.groupby("timestamp")]
        # static objects (signs, permanent clutter): same cell occupied in a large share of all frames
        cell = (g.x1 * 20).round().astype(int).astype(str) + "_" + (g.y2 * 20).round().astype(int).astype(str)
        static_cells = set(cell[cell.map(cell.groupby(cell).size()) > static_share * n_frames])
        open_chains = []   # each: list of rows
        for f in frames:
            t = f.timestamp.iloc[0]
            nxt = []
            used = set()
            for ch in open_chains:
                last = ch[-1]
                if (t - last.timestamp).total_seconds() / 60 > max_gap_min:
                    if len(ch) >= min_frames:
                        chains_out.append(ch)
                    continue
                best, bi = None, 0
                for r in f.itertuples():
                    if r.Index in used:
                        continue
                    iou = _iou(last, r)
                    if iou > bi:
                        best, bi = r, iou
                if best is not None and bi >= iou_min:
                    used.add(best.Index)
                    nxt.append(ch + [best])
                elif len(ch) >= min_frames:
                    chains_out.append(ch)
            for r in f.itertuples():
                if r.Index not in used:
                    c = f"{round(r.x1 * 20)}_{round(r.y2 * 20)}"
                    if c not in static_cells:
                        nxt.append([r])
            open_chains = nxt
        chains_out += [ch for ch in open_chains if len(ch) >= min_frames]
    rows = []
    for ch in chains_out:
        # same vehicle, not a queue of look-alike cars: colour histogram must match along the chain
        h0 = _hist(ch[0].rel_path, ch[0])
        sims = [cv2.compareHist(h0, _hist(r.rel_path, r), cv2.HISTCMP_CORREL) for r in ch[1:]]
        if min(sims) < hist_min:
            continue
        minutes = (ch[-1].timestamp - ch[0].timestamp).total_seconds() / 60
        mid = ch[len(ch) // 2]
        rows.append({"rel_path": mid.rel_path, "camera_id": mid.camera_id, "timestamp": mid.timestamp,
                     "cls": mid.cls, "conf": mid.conf, "x1": mid.x1, "y1": mid.y1, "x2": mid.x2, "y2": mid.y2,
                     "violation": "parked_in_lane", "score": minutes, "minutes": minutes,
                     "first_file": ch[0].rel_path, "last_file": ch[-1].rel_path, "n_frames": len(ch)})
    return pd.DataFrame(rows)


def sheets(df: pd.DataFrame, out_dir, zones, per_sheet=16):
    out_dir.mkdir(parents=True, exist_ok=True)
    for kind, g in df.groupby("violation"):
        tiles = []
        for rel, gg in list(g.sort_values("score", ascending=False).groupby("rel_path", sort=False))[:per_sheet * 4]:
            im = cv2.resize(cv2.imread(str(ROOT / rel)), (352, 288))
            cam = int(gg.camera_id.iloc[0])
            for zk, color in (("crosswalk", (255, 255, 0)), ("box_junction", (0, 200, 255))):
                for p in zones[zk].get(cam, []):
                    cv2.polylines(im, [(p.vertices * [352, 288]).astype(np.int32)], True, color, 1)
            for r in gg.itertuples():
                cv2.rectangle(im, (int(r.x1 * 352), int(r.y1 * 288)), (int(r.x2 * 352), int(r.y2 * 288)), (0, 0, 255), 2)
            cv2.putText(im, f"{len(tiles)} #{cam} {pd.Timestamp(gg.timestamp.iloc[0]):%d %H:%M}", (4, 282), 0, 0.45,
                        (0, 255, 255), 1)
            tiles.append(im)
        for s in range(0, len(tiles), per_sheet):
            t = tiles[s:s + per_sheet]
            while len(t) % 4:
                t.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out_dir / f"{kind}_{s // per_sheet}.jpg"),
                        np.vstack([np.hstack(t[i:i + 4]) for i in range(0, len(t), 4)]))


def main(boxes_file: str, cam_min: int, cam_max: int, verify_weights: str | None = None) -> pd.DataFrame:
    out = path("interim") / "violations"
    boxes = pd.read_parquet(boxes_file)
    boxes = boxes[boxes.camera_id.between(cam_min, cam_max)]
    stale = pd.read_parquet(path("interim") / "stale_frames.parquet")
    boxes = boxes[~boxes.rel_path.isin(stale.loc[stale.is_stale, "rel_path"])]  # frozen feed repeats
    print(f"cameras {cam_min}-{cam_max}: {boxes.camera_id.nunique()} cameras, {boxes.rel_path.nunique()} frames")
    masks_mid = road_masks(boxes, erode=3)     # "middle of the road": >= 3 grid cells from the road edge
    masks_full = road_masks(boxes, erode=0)
    zones = load_zones()
    peds = pedestrians_in_road(boxes, masks_mid, zones["crosswalk"])
    if verify_weights and len(peds):
        from src.analysis.pedestrians_on_road import verify
        n0 = len(peds)
        peds = verify(peds, verify_weights)  # a larger model must also see a non-riding person there
        print(f"pedestrians confirmed by {verify_weights.split('/')[-1]}: {len(peds)}/{n0}")
    parts = [peds,
             vehicles_on_crosswalk(boxes, zones["crosswalk"]),
             stopped_in_box(boxes, zones["box_junction"]),
             parked_in_lane(boxes, masks_full)]
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    cams = pd.read_parquet(path("processed") / "cameras.parquet")[["camera_id", "location", "location_en"]]
    df = df.merge(cams, on="camera_id", how="left")
    df["file"] = df["rel_path"].str.split("/").str[-1]
    df["violation_th"] = df["violation"].map(LABEL_TH)
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "candidates.parquet", index=False)
    sheets(df, out / "sheets", zones)
    print(df.groupby("violation").agg(boxes=("file", "size"), images=("file", "nunique"),
                                      cameras=("camera_id", "nunique")))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", default=str(path("interim") / "boxes_yolo11s.parquet"))
    ap.add_argument("--cam-min", type=int, default=11)
    ap.add_argument("--cam-max", type=int, default=186)
    ap.add_argument("--verify", default=str(path("models") / "yolo11x.pt"), help="'' to skip")
    a = ap.parse_args()
    main(a.boxes, a.cam_min, a.cam_max, a.verify or None)
