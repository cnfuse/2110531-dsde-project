"""Hand-drawn LabelMe polygons (annotations/labelme/<camera_id>.json) -> annotations/road_zones.json.

Every label becomes a zone kind with normalised [x, y] polygons per camera. lane_1..n are kept
as their own kinds so lane order (left -> right in the image) survives. Kinds already in
road_zones.json for cameras without a LabelMe file are kept as they are.
"""
import json

from src.config import ROOT

SRC = ROOT / "annotations" / "labelme"
ZONES = ROOT / "annotations" / "road_zones.json"


def main() -> None:
    zones = json.loads(ZONES.read_text())
    cams = set()
    drawn: dict[str, dict[str, list]] = {}
    for f in sorted(SRC.glob("*.json"), key=lambda p: int(p.stem)):
        d = json.loads(f.read_text())
        w, h = d["imageWidth"], d["imageHeight"]
        cams.add(f.stem)
        for s in d["shapes"]:
            if s["shape_type"] != "polygon" or len(s["points"]) < 3:
                continue
            poly = [[round(x / w, 4), round(y / h, 4)] for x, y in s["points"]]
            drawn.setdefault(s["label"], {}).setdefault(f.stem, []).append(poly)
    # a camera's LabelMe file is the source of truth for that camera: drop its old polygons first
    for kind in [k for k in zones if k != "_doc"]:
        zones[kind] = {c: p for c, p in zones[kind].items() if c not in cams}
    for kind, per_cam in drawn.items():
        zones.setdefault(kind, {}).update(per_cam)
    for kind in [k for k in zones if k != "_doc"]:
        zones[kind] = dict(sorted(zones[kind].items(), key=lambda kv: int(kv[0])))
    zones["_doc"] = ("Hand-marked road zones on each camera's empty-road background (data/interim/backgrounds), "
                     "drawn in LabelMe (annotations/labelme) and converted by src.vision.labelme_to_zones. "
                     "Polygons in normalised image coords [x, y] (0-1, origin top-left). Scope: cameras 11-186. "
                     "road = drivable surface; lane_N = N-th lane from the left of the image; shoulder = road edge "
                     "without a footpath; sidewalk = footpath; crosswalk = zebra crossing; "
                     "box_junction = yellow criss-cross box (no stopping inside).")
    ZONES.write_text(json.dumps(zones, ensure_ascii=False))
    print({k: len(v) for k, v in zones.items() if k != "_doc"})


if __name__ == "__main__":
    main()
