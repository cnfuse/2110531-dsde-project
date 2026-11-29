"""Per-camera empty-road background + automatic zebra-crossing detection.

Background = pixel median of daytime frames spread over the week (moving vehicles vanish).
Zebra crossing = a group of >= MIN_STRIPES bright, elongated, similarly-oriented blobs close together
on the background (white paint on dark asphalt), found with a white top-hat filter.

Outputs (local):
  data/interim/backgrounds/<camera>.jpg
  data/interim/crosswalks/masks.npz          camera -> bool mask (frame size 288x352)
  data/interim/crosswalks/check/<sheet>.jpg  overlays for visual review
"""
import cv2
import numpy as np
import pandas as pd

from src.config import ROOT, path

H, W = 288, 352
MIN_STRIPES = 4


def backgrounds(n: int = 40, force: bool = False) -> dict[int, np.ndarray]:
    out = path("interim") / "backgrounds"
    out.mkdir(parents=True, exist_ok=True)
    imgs = pd.read_parquet(path("processed") / "images_clean.parquet")
    day = imgs[imgs["hour"].between(9, 16)]
    bgs = {}
    for cam, g in day.groupby("camera_id"):
        f = out / f"{cam}.jpg"
        if f.exists() and not force:
            bgs[cam] = cv2.imread(str(f))
            continue
        pick = g.iloc[np.linspace(0, len(g) - 1, min(n, len(g))).astype(int)]
        stack = np.stack([cv2.resize(cv2.imread(str(ROOT / p)), (W, H)) for p in pick["rel_path"]])
        bgs[cam] = np.median(stack, axis=0).astype(np.uint8)
        cv2.imwrite(str(f), bgs[cam])
    return bgs


def _side_by_side(a, b) -> bool:
    """Zebra stripes are offset perpendicular to their long axis; dashed lane lines along it."""
    d = np.array([b[0] - a[0], b[1] - a[1]])
    if np.hypot(*d) < 1e-6:
        return True
    axis = np.array([np.cos(np.deg2rad(a[4])), np.sin(np.deg2rad(a[4]))])
    return abs(d @ axis) / np.hypot(*d) < 0.6        # angle to stripe axis > ~53 deg


def detect_crosswalk(bg: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    sat = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)[..., 1]
    tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    _, bw = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(bw)
    stripes = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if not (12 <= area <= 1500) or y < H * 0.15:      # ignore tiny specks and the sky/overlay band
            continue
        comp = lab == i
        if g[comp].mean() < 140 or sat[comp].mean() > 60:   # paint is bright and unsaturated
            continue
        pts = np.column_stack(np.where(comp))[:, ::-1].astype(np.float32)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
        long_, short = max(rw, rh), max(min(rw, rh), 1)
        if long_ / short < 2.0 or long_ < 6:
            continue
        angle = ang if rw >= rh else ang + 90
        stripes.append((cx, cy, long_, short, angle % 180, i))
    mask = np.zeros((H, W), bool)
    used = set()
    for a in stripes:
        if a[5] in used:
            continue
        # neighbours: similar orientation and length, close by
        grp = [b for b in stripes
               if abs(((b[4] - a[4]) + 90) % 180 - 90) < 15 and 0.5 < b[2] / a[2] < 2
               and np.hypot(b[0] - a[0], b[1] - a[1]) < 1.5 * max(a[2], b[2]) and _side_by_side(a, b)]
        if len(grp) >= MIN_STRIPES:
            m = np.isin(lab, [b[5] for b in grp]).astype(np.uint8)
            hull = cv2.convexHull(cv2.findNonZero(m))
            cv2.fillConvexPoly(m, hull, 1)
            mask |= m.astype(bool)
            used |= {b[5] for b in grp}
    return mask


def main():
    bgs = backgrounds()
    masks = {cam: detect_crosswalk(bg) for cam, bg in bgs.items()}
    out = path("interim") / "crosswalks"
    (out / "check").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "masks.npz", **{str(k): v for k, v in masks.items()})
    cams = sorted(bgs)
    tiles = []
    for cam in cams:
        im = bgs[cam].copy()
        cnts, _ = cv2.findContours(masks[cam].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnts, -1, (0, 0, 255), 2)
        cv2.putText(im, f"#{cam}", (4, 20), 0, 0.6, (0, 255, 255), 2)
        tiles.append(im)
    for s in range(0, len(tiles), 16):
        t = tiles[s:s + 16]
        while len(t) % 4:
            t.append(np.zeros_like(tiles[0]))
        cv2.imwrite(str(out / "check" / f"sheet_{s // 16:02d}.jpg"),
                    np.vstack([np.hstack(t[i:i + 4]) for i in range(0, len(t), 4)]))
    found = [c for c in cams if masks[c].any()]
    print(f"crosswalk found on {len(found)}/{len(cams)} cameras")


if __name__ == "__main__":
    main()
