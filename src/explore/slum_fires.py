"""Probe — official BMA fire incidents in slum communities (FY2563–2566), geocoded.

Each row has date, time of day, community name, address, district, damaged area, injured/dead.
Geocoding with Nominatim (1 req/s, cached): try "<community>, <district>, Bangkok" then the street
address; fall back to the district centroid. Then: hour-of-day profile + ETA from our router at the
real hour (calibrated as in fire_calibration).
"""
import glob
import json
import re

import numpy as np
import pandas as pd

from src.config import path
from src.explore.common import cache_dir, get_cached

NOMINATIM = "https://nominatim.openstreetmap.org/search"
TH_MONTH = {m: i + 1 for i, m in enumerate(["มกราคม", "กุมภาพันธ์", "มีนาคม", "เมษายน", "พฤษภาคม", "มิถุนายน", "กรกฎาคม",
                                              "สิงหาคม", "กันยายน", "ตุลาคม", "พฤศจิกายน", "ธันวาคม"])}
BBOX = (100.3, 13.45, 100.95, 14.0)


def load() -> pd.DataFrame:
    frames = []
    for f in sorted(glob.glob(str(cache_dir("ckan") / "frd_6278898a9f6c9" / "*.csv"))):
        for enc in ("utf-8-sig", "cp874"):
            try:
                frames.append(pd.read_csv(f, encoding=enc))
                break
            except UnicodeDecodeError:
                continue
    d = pd.concat(frames, ignore_index=True).dropna(subset=["vehicle_day"])

    def parse(day, t):
        m = re.search(r"(\d+)\s*เดือน\s*(\S+)\s*พ\.ศ\.\s*(\d{4})", str(day))
        hm = re.search(r"(\d{1,2})[:.](\d{2})", str(t))
        if not m or m.group(2) not in TH_MONTH:
            return pd.NaT
        return pd.Timestamp(int(m.group(3)) - 543, TH_MONTH[m.group(2)], int(m.group(1)),
                            int(hm.group(1)) if hm else 0, int(hm.group(2)) if hm else 0)
    d["ts"] = [parse(a, b) for a, b in zip(d.vehicle_day, d.vehicle_time)]
    d["district"] = d.districtoffice.astype(str).str.strip()
    return d.dropna(subset=["ts"]).reset_index(drop=True)


def geocode(q: str):
    body = get_cached("nominatim", NOMINATIM, {"q": q, "format": "json", "limit": 1, "countrycodes": "th",
                                               "viewbox": ",".join(map(str, BBOX)), "bounded": 1},
                      sleep=1.1)
    r = json.loads(body)
    return (float(r[0]["lat"]), float(r[0]["lon"])) if r else None


def street_part(addr: str) -> str:
    m = re.search(r"((ซอย|ถนน)\S+.*?)(แขวง|$)", str(addr))
    return m.group(1).strip() if m else ""


if __name__ == "__main__":
    d = load()
    import geopandas as gpd
    from src.config import load_config, resolve
    dist = gpd.read_file(resolve(load_config()["osm"]["districts_file"]))
    dist["name_clean"] = dist["name"].str.replace("^เขต", "", regex=True).str.strip()
    cent = dist.set_index("name_clean").geometry.to_crs(32647).centroid.to_crs(4326)
    lat, lon, how = [], [], []
    for r in d.itertuples():
        got, h = None, None
        for q, tag in [(f"{r.scenetype} เขต{r.district} กรุงเทพมหานคร", "community"),
                       (f"{street_part(r.scene)} เขต{r.district} กรุงเทพมหานคร", "street")]:
            if q.strip().startswith("เขต"):
                continue
            got = geocode(q)
            if got:
                h = tag
                break
        if not got and r.district in cent.index:
            got, h = (cent[r.district].y, cent[r.district].x), "district_centroid"
        lat.append(got[0] if got else np.nan); lon.append(got[1] if got else np.nan); how.append(h)
    d["lat"], d["lon"], d["geocode"] = lat, lon, how
    d = d.dropna(subset=["lat"])
    from src.routing.router import Router
    rt = Router()
    k = 1.322  # OSRM factor from fire_calibration
    etas = []
    for r in d.itertuples():
        h = int(np.clip(r.ts.hour, 6, 20))
        wk = r.ts.weekday() >= 5
        st = rt.best_stations(r.lat, r.lon, h, wk)
        free = rt.best_stations(r.lat, r.lon, None, False)
        etas.append((st.eta_s.iloc[0] / 60, free.eta_s.iloc[0] / 60))
    d["eta_hour_min"], d["eta_free_min"] = zip(*etas)
    d["eta_cal_min"] = d.eta_hour_min * k + 1.5
    d.drop(columns=[c for c in d.columns if c.startswith("Unnamed")]).to_parquet(
        path("interim") / "explore" / "slum_fires.parquet", index=False)
    res = {"events": len(d), "geocode": d.geocode.value_counts().to_dict(),
           "hour_profile": d.ts.dt.hour.value_counts().sort_index().to_dict(),
           "share_in_06_20": round(d.ts.dt.hour.between(6, 20).mean(), 3),
           "median_eta_free": round(d.eta_free_min.median(), 2), "median_eta_at_hour": round(d.eta_hour_min.median(), 2),
           "median_eta_calibrated": round(d.eta_cal_min.median(), 2),
           "share_over_10min_calibrated": round((d.eta_cal_min > 10).mean(), 3),
           "injured": float(d.injured.sum()), "died": float(d.died.sum())}
    print(json.dumps(res, ensure_ascii=False, indent=1))
