"""Contact sheets for a HUMAN to find people on the roadway: every frame with any person box.

Deliberately loose (no zone, size or rider filter) so that the reviewer, not the detector, decides.
Each tile is one whole frame at 2x with every person box (conf >= MIN_CONF) outlined, numbered
with a review id that maps back to the file in index.csv.

Outputs (frames show people: local only, never commit):
  data/interim/risk/<tag>_review/<camera>_<date>_<page>.jpg
  data/interim/risk/<tag>_review/index.csv     review_id, camera_id, timestamp, file, n_person
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from src.config import ROOT, path

MIN_CONF = 0.1
COLS, ROWS = 4, 5


def main(cams: list[int], boxes_file: str, tag: str) -> None:
    out = path("interim") / "risk" / f"{tag}_review"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.jpg"):
        f.unlink()
    b = pd.read_parquet(path("interim") / boxes_file)
    p = b[b.camera_id.isin(cams) & (b.cls == "person") & (b.conf >= MIN_CONF)]
    frames = (p.groupby(["camera_id", "rel_path", "timestamp"]).size().rename("n_person").reset_index()
              .sort_values(["camera_id", "timestamp"]).reset_index(drop=True))
    frames.insert(0, "review_id", range(1, len(frames) + 1))
    frames.assign(file=frames.rel_path.str.split("/").str[-1]).drop(columns="rel_path").to_csv(out / "index.csv", index=False)
    for (cam, day), g in frames.groupby(["camera_id", frames.timestamp.dt.date]):
        tiles = []
        for r in g.itertuples():
            im = cv2.imread(str(ROOT / r.rel_path))
            im = cv2.resize(im, (im.shape[1] * 2, im.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            H, W = im.shape[:2]
            for q in p[p.rel_path == r.rel_path].itertuples():
                cv2.rectangle(im, (int(q.x1 * W), int(q.y1 * H)), (int(q.x2 * W), int(q.y2 * H)), (0, 0, 255), 1)
            cv2.rectangle(im, (0, 0), (W, 26), (0, 0, 0), -1)
            cv2.putText(im, f"#{r.review_id}  cam {cam}  {r.timestamp:%a %d %b %H:%M}", (6, 19), 0, 0.6, (0, 255, 255), 2)
            tiles.append(im)
        per = COLS * ROWS
        for s in range(0, len(tiles), per):
            t = tiles[s:s + per]
            while len(t) % COLS:
                t.append(np.zeros_like(tiles[0]))
            sheet = np.vstack([np.hstack(t[i:i + COLS]) for i in range(0, len(t), COLS)])
            cv2.imwrite(str(out / f"{cam}_{day:%m%d}_{s // per + 1:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{len(frames)} frames -> {out.relative_to(ROOT)}", frames.groupby("camera_id").size().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", type=int, nargs="+", default=[239, 432, 542, 619])
    ap.add_argument("--boxes", default="boxes_yolo26x.parquet")
    ap.add_argument("--tag", default="pathumwan")
    a = ap.parse_args()
    main(a.cams, a.boxes, a.tag)
