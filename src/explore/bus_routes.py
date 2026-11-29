"""Probe — do cameras on roads with more bus routes actually see more buses?

OSM bus route relations (Overpass, `out geom`) → number of distinct routes whose ways pass within
40 m of each camera. Compared to mean detected buses per image (camera_hourly.n_bus) as a cheap
external check of the `bus` class, and as a possible feature for the density model.
"""
import json
import time

import numpy as np
import pandas as pd
import requests
from scipy.stats import spearmanr

from src.config import path
from src.explore.common import cache_dir, cameras, haversine_m

OVERPASS = "https://overpass-api.de/api/interpreter"
NEAR_M = 40


def fetch() -> dict:
    f = cache_dir("osm_bus") / "bus_routes.json"
    if not f.exists():
        c = cameras()
        bb = f"({c.latitude.min() - .01},{c.longitude.min() - .01},{c.latitude.max() + .01},{c.longitude.max() + .01})"
        q = f'[out:json][timeout:300];relation["route"="bus"]{bb};out geom;'
        for attempt in range(6):
            r = requests.post(OVERPASS, data={"data": q}, headers={"User-Agent": "bkk-fire-routing-student/1.0"}, timeout=400)
            if r.ok:
                break
            time.sleep(30 * (attempt + 1))
        r.raise_for_status()
        f.write_text(r.text)
    return json.loads(f.read_text())


def routes_per_camera(data: dict) -> pd.Series:
    cams = cameras()
    counts = np.zeros(len(cams), dtype=int)
    for rel in data["elements"]:
        pts = [(g["lat"], g["lon"]) for m in rel.get("members", []) if m["type"] == "way" for g in m.get("geometry", [])]
        if not pts:
            continue
        p = np.array(pts)
        d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None], p[None, :, 0], p[None, :, 1])
        counts += (d.min(axis=1) <= NEAR_M)
    return pd.Series(counts, index=cams.camera_id, name="n_bus_routes")


if __name__ == "__main__":
    data = fetch()
    rc = routes_per_camera(data)
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    day = ch[ch.hour.between(9, 16)].groupby("camera_id").agg(n_bus=("n_bus", "mean"), n_total=("n_total", "mean"))
    day["bus_share"] = day.n_bus / day.n_total
    df = day.join(rc)
    res = {"relations": len(data["elements"]), "cams_with_route": int((df.n_bus_routes > 0).sum()),
           "routes_per_cam_median": float(df.n_bus_routes.median()),
           "spearman_routes_vs_bus_per_img": round(spearmanr(df.n_bus_routes, df.n_bus).statistic, 3),
           "spearman_routes_vs_bus_share": round(spearmanr(df.n_bus_routes, df.bus_share).statistic, 3),
           "bus_per_img_no_route": round(df[df.n_bus_routes == 0].n_bus.mean(), 3),
           "bus_per_img_5plus_routes": round(df[df.n_bus_routes >= 5].n_bus.mean(), 3)}
    df.to_parquet(path("interim") / "explore" / "camera_bus_routes.parquet")
    print(json.dumps(res, indent=1))
