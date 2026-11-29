"""Flag stale (frozen) frames: the BMA server sometimes re-serves an old frame under a new
timestamp, re-encoded so md5 differs. Consecutive real frames 10 min apart always differ in the
road area; a near-zero pixel difference to the previous frame means a repeated frame.

Output: data/interim/stale_frames.parquet (rel_path, camera_id, timestamp, mad_prev, is_stale)
"""
import cv2
import numpy as np
import pandas as pd

from src.config import ROOT, path

STALE_MAD = 0.5   # mean abs grayscale diff (0-255) on an 88x72 thumbnail; repeats are ~0, real frames >= 1


def main() -> pd.DataFrame:
    imgs = pd.read_parquet(path("processed") / "images_clean.parquet").sort_values(["camera_id", "timestamp"])
    rows = []
    for cam, g in imgs.groupby("camera_id"):
        prev = None
        for r in g.itertuples():
            t = cv2.resize(cv2.imread(str(ROOT / r.rel_path), cv2.IMREAD_GRAYSCALE), (88, 72),
                           interpolation=cv2.INTER_AREA).astype(np.float32)
            mad = float(np.abs(t - prev).mean()) if prev is not None else np.nan
            rows.append((r.rel_path, cam, r.timestamp, mad))
            prev = t
    df = pd.DataFrame(rows, columns=["rel_path", "camera_id", "timestamp", "mad_prev"])
    df["is_stale"] = df["mad_prev"] < STALE_MAD
    df.to_parquet(path("interim") / "stale_frames.parquet", index=False)
    return df


if __name__ == "__main__":
    d = main()
    print(f"stale frames: {d.is_stale.sum()} / {len(d)} ({d.is_stale.mean():.1%})")
    s = d.groupby("camera_id").is_stale.mean().sort_values(ascending=False)
    print("cameras with >5% stale:", s[s > 0.05].round(3).to_dict())
    print(d.mad_prev.describe(percentiles=[.001, .01, .05, .5]).round(2))
