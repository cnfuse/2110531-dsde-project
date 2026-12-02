"""Guess lane polygons from the painted lines on an empty-road background (pre-labels only).

  1. bright thin marks (top-hat after CLAHE) inside the road polygons -> Hough segments,
     dropping near-horizontal ones (stop lines, crosswalk stripes)
  2. vanishing point = point most segments point at (RANSAC, length-weighted)
  3. segments grouped by their angle seen from the VP; a group counts as a lane line only if it
     is long enough in total and repeats down the road (rules out painted text such as "MC")
  4. lanes = wedges between neighbouring lines (and the road edges), clipped to each road polygon

Straight lines through one VP only: curved roads and junctions without markings come out
poorly or empty. Everything is meant to be corrected by hand in LabelMe.
"""
import cv2
import numpy as np
from shapely.geometry import Polygon

MIN_ANGLE = 25         # deg from horizontal; flatter segments are not lane lines
GROUP_GAP = 1.2        # deg between segments (seen from the VP) that starts a new line
MIN_LINE_LEN = 25      # px of paint per line
MIN_SPREAD = 0.12      # share of image height a line's segments must cover
MIN_LANE_PX = 22       # neighbouring lines closer than this near the camera are merged
MIN_LANE_AREA = 150    # px^2; smaller pieces are slivers along the road edge


def _segments(img: np.ndarray, roads: list[Polygon]) -> np.ndarray:
    g = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    m = (th > 30).astype(np.uint8) * 255
    road = np.zeros_like(m)
    for r in roads:
        cv2.fillPoly(road, [np.array(r.exterior.coords, np.int32)], 255)
    L = cv2.HoughLinesP(m & road, 1, np.pi / 180, 12, minLineLength=8, maxLineGap=6)
    if L is None:
        return np.zeros((0, 4))
    L = L.reshape(-1, 4).astype(float)
    ang = np.degrees(np.arctan2(np.abs(L[:, 3] - L[:, 1]), np.abs(L[:, 2] - L[:, 0])))
    return L[ang > MIN_ANGLE]


def _vanishing_point(L: np.ndarray, iters: int = 3000, tol: float = 2.5):
    rng = np.random.default_rng(0)
    p, d = L[:, :2], L[:, 2:] - L[:, :2]
    ln = np.linalg.norm(d, axis=1)
    mid = p + d / 2
    best, vp, inliers = -1.0, None, None
    for _ in range(iters):
        i, j = rng.choice(len(L), 2, replace=False)
        A = np.array([d[i], -d[j]]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        cand = p[i] + np.linalg.solve(A, p[j] - p[i])[0] * d[i]
        v = cand - mid
        cos = np.abs((v * d).sum(1)) / (np.linalg.norm(v, axis=1) * ln + 1e-9)
        inl = np.degrees(np.arccos(np.clip(cos, -1, 1))) < tol
        if ln[inl].sum() > best:
            best, vp, inliers = ln[inl].sum(), cand, inl
    return vp, inliers


def auto_lanes(img: np.ndarray, roads: list[Polygon]) -> list[Polygon]:
    """lane polygons in pixel coords, ordered left -> right; [] when no lines are found."""
    H, W = img.shape[:2]
    roads = [r for r in roads if r.is_valid and r.area > 0]
    L = _segments(img, roads)
    if len(L) < 3 or not roads:
        return []
    vp, inl = _vanishing_point(L)
    L = L[inl]
    mid = (L[:, :2] + L[:, 2:]) / 2
    ln = np.linalg.norm(L[:, 2:] - L[:, :2], axis=1)
    th = np.degrees(np.arctan2(mid[:, 0] - vp[0], mid[:, 1] - vp[1]))
    o = np.argsort(th)
    th, ln, ys = th[o], ln[o], mid[o, 1]
    cuts = np.flatnonzero(np.diff(th) > GROUP_GAP) + 1
    groups = [g for g in np.split(np.arange(len(th)), cuts)
              if ln[g].sum() >= MIN_LINE_LEN and np.ptp(ys[g]) >= MIN_SPREAD * H]
    if not groups:
        return []
    # each line as its x on a row near the camera, merging lines too close to be two lanes apart
    y_ref = max(r.bounds[3] for r in roads) * 0.9
    xs = []
    for g in groups:
        x = vp[0] + np.tan(np.radians(np.average(th[g], weights=ln[g]))) * (y_ref - vp[1])
        if not xs or x - xs[-1] > MIN_LANE_PX:
            xs.append(x)
    far = 6 * H  # wedges reach well past the frame so clipping to the road decides the shape
    ray = lambda x: (vp[0] + (x - vp[0]) * (far - vp[1]) / (y_ref - vp[1]), far)
    edges = [-5 * W] + xs + [6 * W]
    lanes = []
    for a, b in zip(edges, edges[1:]):
        wedge = Polygon([tuple(vp), ray(a), ray(b)]).buffer(0)
        for r in roads:
            piece = wedge.intersection(r)
            for g in getattr(piece, "geoms", [piece]):
                if g.geom_type == "Polygon" and g.area >= MIN_LANE_AREA:
                    lanes.append(g.simplify(1.0))
    return sorted(lanes, key=lambda g: g.centroid.x)
