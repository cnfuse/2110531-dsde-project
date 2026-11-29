"""Probe — external ground truth for the YOLO counts.

(a) BMA traffic-volume surveys 2568–2569 (manual counts per crossroad, periods 7-9 / 9-17 / 17-19)
(b) OTP 2565 hourly speed/density/volume from CCTV analytics (Sep 2022, 162 points)
Neither is the same week, so only *scale-free* things are compared: time-of-day shape and
vehicle mix at the same place. Our PCU/image is vehicles-in-frame (≈ density), not flow.
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import path
from src.explore.common import cache_dir, nearest_camera

MATCH_M = 300
CLASSES = ["Car", "Van", "Bus", "Minibus", "Truck", "3Cycle"]
PERIODS = {"7-9": [7, 8], "9-17": list(range(9, 17)), "17-19": [17, 18]}


def bma_counts() -> pd.DataFrame:
    fs = sorted(glob.glob(str(cache_dir("ckan") / "traffic_volume256*" / "*.csv")))
    v = pd.concat([pd.read_csv(f, thousands=",", na_values=["-", " - ", "  -   "]) for f in fs], ignore_index=True)
    v["lat"], v["lon"] = pd.to_numeric(v["Lat."], errors="coerce"), pd.to_numeric(v["Lon."], errors="coerce")
    v = v[v.lat.between(13, 14.5) & v.lon.between(100, 101)].copy()
    nc = nearest_camera(v.lat.values, v.lon.values)
    v["camera_id"], v["dist_m"] = nc.camera_id.values, nc.dist_m.values
    v = v[v.dist_m <= MATCH_M]
    for p in PERIODS:
        cols = [f"{c}_{p}" for c in CLASSES if f"{c}_{p}" in v]
        v[f"vol_{p}"] = v[cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    # one site = all approaches (roads) of a crossroad summed, averaged over survey dates
    site = (v.groupby(["camera_id", "Crossroads", "Date"]).agg(dist_m=("dist_m", "first"),
            **{f"vol_{p}": (f"vol_{p}", "sum") for p in PERIODS},
            bus=("Bus_9-17", lambda s: pd.to_numeric(s, errors="coerce").sum()),
            truck=("Truck_9-17", lambda s: pd.to_numeric(s, errors="coerce").sum()),
            car=("Car_9-17", lambda s: pd.to_numeric(s, errors="coerce").sum()))
            .groupby("camera_id").mean(numeric_only=True))
    return site


def ours() -> pd.DataFrame:
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    return ch[~ch.is_weekend]


def test_bma(site: pd.DataFrame, ch: pd.DataFrame) -> dict:
    rows = []
    for cam, s in site.iterrows():
        c = ch[ch.camera_id == cam]
        if c.empty:
            continue
        per_hr = c.groupby("hour").pcu.mean()
        r = {"camera_id": cam, "dist_m": s.dist_m}
        for p, hrs in PERIODS.items():
            r[f"bma_per_hr_{p}"] = s[f"vol_{p}"] / len(hrs)
            r[f"ours_{p}"] = per_hr.reindex(hrs).mean()
        r["bma_pm_over_am"] = r["bma_per_hr_17-19"] / r["bma_per_hr_7-9"]
        r["ours_pm_over_am"] = r["ours_17-19"] / r["ours_7-9"]
        heavy = c[c.hour.between(9, 16)]
        r["bma_heavy_share"] = (s.bus + s.truck) / (s.bus + s.truck + s.car)
        r["ours_heavy_share"] = (heavy.n_bus.sum() + heavy.n_truck.sum()) / (heavy.n_bus.sum() + heavy.n_truck.sum() + heavy.n_car.sum())
        rows.append(r)
    df = pd.DataFrame(rows)
    out = {"n_sites": len(df), "sites": df.round(3).to_dict("records")}
    if len(df) >= 4:
        out["spearman_level_9-17"] = round(spearmanr(df["bma_per_hr_9-17"], df["ours_9-17"]).statistic, 3)
        out["spearman_pm_over_am"] = round(spearmanr(df.bma_pm_over_am, df.ours_pm_over_am).statistic, 3)
        out["spearman_heavy_share"] = round(spearmanr(df.bma_heavy_share, df.ours_heavy_share).statistic, 3)
    return out


def test_otp(ch: pd.DataFrame) -> dict:
    o = pd.read_csv(cache_dir("ckan") / "otp_66_05" / "otp_66_05.csv", thousands=",")
    o = o[o.date_type == "working"].copy()
    o["hour"] = pd.to_datetime(o.time_start, format="%H:%M:%S").dt.hour
    for c in ["speed", "density", "volume"]:
        o[c] = pd.to_numeric(o[c], errors="coerce")
    pts = o.drop_duplicates("id")[["id", "name", "latitude", "longitude", "organization"]].reset_index(drop=True)
    nc = nearest_camera(pts.latitude.values, pts.longitude.values)
    pts["camera_id"], pts["dist_m"] = nc.camera_id.values, nc.dist_m.values
    pts = pts[pts.dist_m <= MATCH_M]
    rows = []
    for _, p in pts.iterrows():
        prof = o[o.id == p.id].groupby("hour")[["speed", "density", "volume"]].mean()
        mine = ch[ch.camera_id == p.camera_id].groupby("hour").pcu.mean()
        j = prof.join(mine, how="inner").dropna()
        if len(j) < 8:
            continue
        rows.append({"otp_id": p.id, "name": p["name"][:40], "org": p.organization, "camera_id": p.camera_id,
                     "dist_m": round(p.dist_m), "n_hours": len(j),
                     "r_density": round(pearsonr(j.density, j.pcu).statistic, 3),
                     "r_volume": round(pearsonr(j.volume, j.pcu).statistic, 3),
                     "r_speed": round(pearsonr(j.speed, j.pcu).statistic, 3)})
    df = pd.DataFrame(rows)
    return {"n_pairs": len(df), "median_r_density": df.r_density.median(), "median_r_volume": df.r_volume.median(),
            "median_r_speed": df.r_speed.median(), "pairs": df.to_dict("records")}


if __name__ == "__main__":
    ch = ours()
    res = {"bma_survey": test_bma(bma_counts(), ch), "otp_hourly": test_otp(ch)}
    (path("interim") / "explore").mkdir(exist_ok=True)
    (path("interim") / "explore" / "ground_truth.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
