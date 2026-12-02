"""Per-frame accident-risk features from YOLO boxes + hand-drawn LabelMe zones (annotations/labelme).

Counts (objects whose ground point lies inside the camera's labelled scene, conf >= COUNT_CONF):
  risk_dense_ped          people who are not riders/passengers
  risk_dense_motorcycle   motorcycle boxes, plus riders whose bike was only found at low confidence
  risk_dense_car          car + truck (pick-ups are "truck" in COCO)
  risk_dense_bus
Flags:
  risk_ped_in_road        pedestrians with feet on road / lane / shoulder / box junction,
                          and not on a crosswalk or sidewalk (with an EDGE margin on both)
  risk_lane_straddle      vehicles whose footprint (bottom 15% x central 50% of the box) is split over >= 2 lanes,
                          the smaller share >= MIN_SHARE (a still frame cannot tell straddling
                          from changing lanes, so both are one flag)

Boxes come from src.vision.detect_boxes run at conf 0.05: the low-confidence motorcycle boxes are
used only to recognise riders (YOLO often finds the rider but not the bike under them). A person
still flagged on the road is checked once more on a 4x crop around and below them (RiderCheck);
a bike found there makes them a rider (moved from the pedestrian to the motorcycle count).

Outputs: reports/risk_<tag>.csv (one row per frame), reports/risk_<tag>.md,
         data/interim/risk/<tag>/ flag contact sheets, data/interim/risk/<tag>/counts/ every frame with
         its counted boxes (frames show people: local only, never commit)
"""
import argparse
import json

import cv2
import numpy as np
import pandas as pd
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from src.analysis.pedestrians_on_road import not_riding
from src.config import ROOT, path

LABELME = ROOT / "annotations" / "labelme"
COUNT_CONF = 0.25      # counting threshold (all classes)
PED_CONF = 0.35        # a person must be this sure before we flag them on the road
RIDE_CONF = 0.05       # any motorcycle/bicycle this sure under a person makes them a rider
MIN_SHARE = 0.25
FOOT = 0.15            # bottom share of a vehicle box used as its footprint ...
FOOT_W = 0.5           # ... and its central share of the width: on oblique views the full bottom edge
                       # of an upright box sweeps across diagonal lanes the car is not in
MIN_PED_H = 0.05       # flag only objects big enough (box height / image height) to place them
MIN_VEH_H = 0.06       # in a zone: far-field boxes sit where lanes and kerbs are a few px wide
EDGE = 0.02            # feet must be this far (normalised) inside the road and away from crosswalk/
                       # sidewalk: people waiting on the kerb stand just outside hand-drawn edges
ROAD_KINDS = ("road", "shoulder", "box_junction")
SAFE_KINDS = ("crosswalk", "sidewalk")
VEH = ("car", "truck", "bus", "motorcycle")


def load_zones(cam: int) -> dict | None:
    f = LABELME / f"{cam}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    w, h = d["imageWidth"], d["imageHeight"]
    z: dict[str, list] = {}
    for s in d["shapes"]:
        if s["shape_type"] == "polygon" and len(s["points"]) >= 3:
            z.setdefault(s["label"], []).append(Polygon([(x / w, y / h) for x, y in s["points"]]).buffer(0))
    lanes = {k: unary_union(v) for k, v in z.items() if k.startswith("lane_")}
    road = unary_union([p for k in ROAD_KINDS for p in z.get(k, [])] + list(lanes.values()))
    safe = unary_union([p for k in SAFE_KINDS for p in z.get(k, [])])
    return {"lanes": lanes, "road": road, "safe": safe, "scene": road.union(safe), "raw": z,
            "road_core": road.buffer(-EDGE), "safe_wide": safe.buffer(EDGE)}


class RiderCheck:
    """re-detect motorcycle/bicycle on an upscaled crop around a person: at 352x288 the bike under
    a rider is often too small (or too dark) for the full-frame pass."""

    def __init__(self, weights: str, conf: float = 0.15, scale: int = 4):
        from ultralytics import YOLO
        from src.vision.infer import _device
        self.model, self.device, self.conf, self.scale = YOLO(weights), _device(), conf, scale

    def __call__(self, rel: str, r) -> bool:
        im = cv2.imread(str(ROOT / rel))
        H, W = im.shape[:2]
        w, h = r.x2 - r.x1, r.y2 - r.y1
        x1, x2 = max(0, int((r.x1 - w) * W)), min(W, int((r.x2 + w) * W))
        y1, y2 = max(0, int((r.y1 - 0.2 * h) * H)), min(H, int((r.y2 + 0.6 * h) * H))
        crop = cv2.resize(im[y1:y2, x1:x2], None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_CUBIC)
        res = self.model.predict(crop, imgsz=640, conf=self.conf, classes=[1, 3], device=self.device, verbose=False)[0]
        # the bike must sit under the person: overlap the person's lower half in crop coords
        px1, px2 = (r.x1 * W - x1) * self.scale, (r.x2 * W - x1) * self.scale
        py_mid, py2 = ((r.y1 + h / 2) * H - y1) * self.scale, (r.y2 * H - y1) * self.scale
        for bx1, by1, bx2, by2 in res.boxes.xyxy.tolist():
            if min(bx2, px2) > max(bx1, px1) and min(by2, py2 + (py2 - py_mid)) > max(by1, py_mid):
                return True
        return False


def frame_features(b: pd.DataFrame, zones: dict, is_rider=None) -> tuple[dict, list, list]:
    """b = all boxes of one frame. Returns the feature row, the flagged boxes (for sheets) and the
    counted boxes as (count label, box) for the counting images.
    is_rider(rel_path, box) -> bool double-checks people who would be flagged on the road."""
    foot = lambda r: Point((r.x1 + r.x2) / 2, r.y2)
    in_scene = np.array([zones["scene"].contains(foot(r)) for r in b.itertuples()], bool)
    strong = b[(b.conf >= COUNT_CONF) & in_scene]
    persons = strong[strong.cls == "person"]
    ride = b[(b.cls.isin(["motorcycle", "bicycle"])) & (b.conf >= RIDE_CONF)]
    others = pd.concat([ride, strong[strong.cls.isin(["car", "truck", "bus"])]])
    walking = persons[not_riding(persons, others)] if len(persons) else persons
    # riders whose bike only showed up below COUNT_CONF still mean one more motorcycle
    riders = persons.drop(walking.index)
    strong_moto = strong[strong.cls == "motorcycle"]
    extra = 0
    for r in riders.itertuples():
        pb = box(r.x1, r.y1, r.x2, r.y2)
        if not any(pb.intersects(box(m.x1, m.y1, m.x2, m.y2)) for m in strong_moto.itertuples()):
            extra += 1
    flags, late_riders, late = [], 0, set()
    for r in walking[(walking.conf >= PED_CONF) & (walking.y2 - walking.y1 >= MIN_PED_H)].itertuples():
        f = foot(r)
        if zones["road_core"].contains(f) and not zones["safe_wide"].contains(f):
            if is_rider is not None and is_rider(r.rel_path, r):
                late_riders += 1
                late.add(r.Index)
            else:
                flags.append(("ped_in_road", r))
    for r in strong[strong.cls.isin(VEH) & (strong.y2 - strong.y1 >= MIN_VEH_H)].itertuples():
        pad = (1 - FOOT_W) / 2 * (r.x2 - r.x1)
        fp = box(r.x1 + pad, r.y2 - FOOT * (r.y2 - r.y1), r.x2 - pad, r.y2)
        share = {k: fp.intersection(L).area for k, L in zones["lanes"].items()}
        tot = sum(share.values())
        if tot and sum(a / tot >= MIN_SHARE for a in share.values()) >= 2:
            flags.append(("lane_straddle", r))
    n = lambda c: int((strong.cls == c).sum())
    row = {"risk_dense_ped": len(walking) - late_riders,
           "risk_dense_motorcycle": n("motorcycle") + extra + late_riders,
           "risk_dense_car": n("car") + n("truck"), "risk_dense_bus": n("bus"),
           "risk_ped_in_road": sum(k == "ped_in_road" for k, _ in flags),
           "risk_lane_straddle": sum(k == "lane_straddle" for k, _ in flags),
           "n_truck": n("truck"), "n_riders": len(riders) + late_riders, "n_riders_crop_check": late_riders}
    label = {"car": "car", "truck": "car", "bus": "bus", "motorcycle": "motorcycle"}
    counted = [("ped", r) for r in walking.itertuples() if r.Index not in late]
    counted += [("rider", r) for r in riders.itertuples()] + [("rider", r) for r in walking.itertuples() if r.Index in late]
    counted += [(label[r.cls], r) for r in strong.itertuples() if r.cls in label]
    return row, flags, counted


COUNT_COL = {"ped": (0, 165, 255), "rider": (0, 255, 255), "motorcycle": (0, 200, 0), "car": (255, 120, 0),
             "bus": (0, 0, 255)}  # BGR


def count_images(counted: dict, rows: pd.DataFrame, out_dir, scale: int = 2, per_sheet: int = 12) -> None:
    """every frame with its counted boxes (colour = class) and the four counts in a header bar;
    plus one contact sheet per camera per 12 frames."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    by_cam: dict = {}
    for r in rows.itertuples():
        im = cv2.imread(str(ROOT / r.rel_path))
        im = cv2.resize(im, (im.shape[1] * scale, im.shape[0] * scale), interpolation=cv2.INTER_CUBIC)
        H, W = im.shape[:2]
        for lab, b in counted.get(r.rel_path, []):
            cv2.rectangle(im, (int(b.x1 * W), int(b.y1 * H)), (int(b.x2 * W), int(b.y2 * H)), COUNT_COL[lab],
                          1 if lab == "rider" else 2)
        bar = np.full((44, W, 3), 30, np.uint8)
        cv2.putText(bar, f"#{r.camera_id} {r.timestamp:%a %d %b %H:%M}", (6, 17), 0, 0.5, (255, 255, 255), 1)
        x = 6
        for lab, key in (("ped", "risk_dense_ped"), ("motorcycle", "risk_dense_motorcycle"),
                         ("car", "risk_dense_car"), ("bus", "risk_dense_bus")):
            txt = f"{lab} {getattr(r, key)}"
            cv2.putText(bar, txt, (x, 37), 0, 0.5, COUNT_COL[lab], 1)
            x += 18 + cv2.getTextSize(txt, 0, 0.5, 1)[0][0]
        tile = np.vstack([bar, im])
        cv2.imwrite(str(out_dir / f"{r.camera_id}_{r.timestamp:%H%M}.jpg"), tile)
        by_cam.setdefault(r.camera_id, []).append(cv2.resize(tile, (tile.shape[1] // 2, tile.shape[0] // 2)))
    for cam, tiles in by_cam.items():
        for s in range(0, len(tiles), per_sheet):
            t = tiles[s:s + per_sheet]
            while len(t) % 4:
                t.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out_dir / f"sheet_{cam}_{s // per_sheet:02d}.jpg"),
                        np.vstack([np.hstack(t[i:i + 4]) for i in range(0, len(t), 4)]))


def sheets(flagged: dict, zones: dict, out_dir, per_sheet: int = 16) -> None:
    """one contact sheet per (kind, camera): zones + flagged boxes, newest score first."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in out_dir.glob("*.jpg"):
        f.unlink()
    by_kind: dict = {}
    for (rel, cam, ts), items in flagged.items():
        for kind, r in items:
            by_kind.setdefault((kind, cam), {}).setdefault((rel, ts), []).append(r)
    for (kind, cam), frames in by_kind.items():
        z = zones[cam]
        tiles = []
        for (rel, ts), rs in sorted(frames.items(), key=lambda kv: kv[0][1]):
            im = cv2.resize(cv2.imread(str(ROOT / rel)), (352, 288))
            ov = im.copy()
            for k, color in (("crosswalk", (0, 200, 0)), ("sidewalk", (0, 220, 255))):
                for p in z["raw"].get(k, []):
                    cv2.fillPoly(ov, [(np.array(p.exterior.coords) * [352, 288]).astype(np.int32)], color)
            if kind == "lane_straddle":
                for L in z["lanes"].values():
                    for g in getattr(L, "geoms", [L]):
                        cv2.polylines(im, [(np.array(g.exterior.coords) * [352, 288]).astype(np.int32)], True, (255, 0, 255), 1)
            im = cv2.addWeighted(ov, 0.3, im, 0.7, 0)
            for r in rs:
                cv2.rectangle(im, (int(r.x1 * 352), int(r.y1 * 288)), (int(r.x2 * 352), int(r.y2 * 288)), (0, 0, 255), 2)
            cv2.putText(im, f"#{cam} {ts:%H:%M} n={len(rs)}", (4, 282), 0, 0.45, (0, 255, 255), 1)
            tiles.append(im)
        for s in range(0, len(tiles), per_sheet):
            t = tiles[s:s + per_sheet]
            while len(t) % 4:
                t.append(np.zeros_like(tiles[0]))
            cv2.imwrite(str(out_dir / f"{kind}_{cam}_{s // per_sheet}.jpg"),
                        np.vstack([np.hstack(t[i:i + 4]) for i in range(0, len(t), 4)]))


def _md(t: pd.DataFrame) -> str:
    rows = [list(map(str, t.columns)), ["---"] * len(t.columns)] + [list(map(str, r)) for r in t.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def report(df: pd.DataFrame, tag: str, boxes_file: str) -> str:
    cols = ["risk_dense_ped", "risk_dense_motorcycle", "risk_dense_car", "risk_dense_bus",
            "risk_ped_in_road", "risk_lane_straddle"]
    per_cam = df.groupby(["camera_id", "location"])[cols].agg(["sum", "mean"])
    flagged = df.groupby(["camera_id", "location"]).agg(
        frames=("file", "size"), frames_ped_in_road=("risk_ped_in_road", lambda s: int((s > 0).sum())),
        frames_lane_straddle=("risk_lane_straddle", lambda s: int((s > 0).sum())))
    hourly = df.groupby(df.timestamp.dt.hour)[cols].mean().round(2)
    lines = [f"# ค่าความเสี่ยงรายภาพ — {tag}", "",
             f"โมเดล: `{boxes_file}` · โซน: `annotations/labelme/` · ไฟล์เต็ม: `reports/risk_{tag}.csv`", "",
             "> flag เป็น **ผู้ต้องสงสัยให้คนตรวจ** ไม่ใช่คำตัดสิน — ภาพนิ่งห่างกัน ~10 นาที; ไม่มีการอ่านป้ายทะเบียน", "",
             "## สรุปรายกล้อง", "", _md(flagged.reset_index()), "",
             "## ค่าเฉลี่ยต่อภาพ (รายกล้อง)", "",
             _md(per_cam.xs("mean", axis=1, level=1).round(2).reset_index()), "",
             "## ค่าเฉลี่ยต่อภาพ รายชั่วโมง (4 กล้องรวม)", "", _md(hourly.reset_index()), ""]
    for col, title in (("risk_ped_in_road", "ภาพที่มีคนบนผิวถนน/ไหล่ทาง นอกทางม้าลาย/ทางเท้า"),
                       ("risk_lane_straddle", "ภาพที่มีรถคร่อมเลน/เปลี่ยนเลน")):
        g = df[df[col] > 0].sort_values(["camera_id", "timestamp"])
        lines += [f"## {title} — {len(g)} ภาพ", "", "| กล้อง | เวลา | จำนวน | ไฟล์ |", "|---|---|---|---|"]
        lines += [f"| {r.camera_id} | {r.timestamp:%H:%M} | {getattr(r, col)} | `{r.file}` |" for r in g.itertuples()]
        lines.append("")
    return "\n".join(lines)


def main(cams: list[int], date: str, boxes_file: str, tag: str, rider_weights: str | None) -> pd.DataFrame:
    b = pd.read_parquet(path("interim") / boxes_file)
    b = b[b.camera_id.isin(cams) & (b.timestamp.dt.strftime("%Y-%m-%d") == date)]
    # frames with zero boxes leave no rows: take the frame list from the detector's seen-file
    seen = (path("interim") / boxes_file).with_suffix(".seen.txt").read_text().splitlines()
    im = pd.read_parquet(path("processed") / "images_clean.parquet")
    im = im[im.rel_path.isin(seen) & im.camera_id.isin(cams) & (im.timestamp.dt.strftime("%Y-%m-%d") == date)]
    info = pd.read_csv(ROOT / "annotations" / "camera_districts.csv", encoding="utf-8-sig").set_index("camera_id")
    zones = {c: load_zones(c) for c in cams}
    is_rider = RiderCheck(rider_weights) if rider_weights else None
    rows, flagged, counted = [], {}, {}
    for r in im.sort_values(["camera_id", "timestamp"]).itertuples():
        if zones[r.camera_id] is None:
            continue
        row, flags, counted[r.rel_path] = frame_features(b[b.rel_path == r.rel_path], zones[r.camera_id], is_rider)
        rows.append({"camera_id": r.camera_id, "location": info.location.get(r.camera_id, ""),
                     "timestamp": r.timestamp, "light": r.light, "file": r.rel_path.split("/")[-1], **row})
        if flags:
            flagged[(r.rel_path, r.camera_id, r.timestamp)] = flags
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "reports" / f"risk_{tag}.csv", index=False)
    (ROOT / "reports" / f"risk_{tag}.md").write_text(report(df, tag, boxes_file))
    sheets(flagged, zones, path("interim") / "risk" / tag)
    count_images(counted, df.assign(rel_path=[f"data/raw/images/{c}/{f}" for c, f in zip(df.camera_id, df.file)]),
                 path("interim") / "risk" / tag / "counts")
    print(df.groupby("camera_id")[["risk_dense_ped", "risk_dense_motorcycle", "risk_dense_car", "risk_dense_bus",
                                    "risk_ped_in_road", "risk_lane_straddle"]].sum())
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", type=int, nargs="+", default=[239, 432, 542, 619])
    ap.add_argument("--date", default="2026-08-28")
    ap.add_argument("--boxes", default="boxes_yolo26x.parquet")
    ap.add_argument("--tag", default="pathumwan_20260828")
    ap.add_argument("--rider-weights", default=str(path("models") / "yolo26x.pt"),
                    help="model for the crop re-check of people flagged on the road; '' to skip")
    a = ap.parse_args()
    main(a.cams, a.date, a.boxes, a.tag, a.rider_weights or None)
