"""Probe — BMA road-flood sensors (via ThaiWater API) during the CCTV week.

262 water-on-road sensors (BMA Drainage Dept), 10-minute readings (cm) with history:
  /public/flood_road                                   → station list + lat/lon
  /public/flood_road_graph?station_id=&date_start=&date_end=  → 10-min series
Questions: did roads near cameras actually flood in 25–31 Aug, and what did traffic (CI) do then?
Output: data/interim/explore/flood_road_10min.parquet, flood_road_stations.parquet
"""
import json

import numpy as np
import pandas as pd

from src.config import path
from src.explore.common import cfg, get_cached, haversine_m, nearest_camera

API = "https://api-v3.thaiwater.net/api/v1/thaiwater30/public"
WET_CM = 5            # water depth that counts as "road flooded"
NEAR_M = 1000


def stations() -> pd.DataFrame:
    d = json.loads(get_cached("thaiwater", f"{API}/flood_road", name="flood_road_stations.json"))["data"]
    st = pd.DataFrame([{"station_id": x["station"]["id"], "name": x["station"]["floodroad_name"]["th"],
                        "code": x["station"].get("floodroad_oldcode"), "lat": x["station"]["floodroad_lat"],
                        "lon": x["station"]["floodroad_long"], "district": x["geocode"]["amphoe_name"]["th"]} for x in d])
    nc = nearest_camera(st.lat.values, st.lon.values)
    st["camera_id"], st["cam_dist_m"] = nc.camera_id.values, nc.dist_m.values
    return st


def series(st: pd.DataFrame) -> pd.DataFrame:
    c = cfg()
    frames = []
    for sid in st.station_id:
        body = get_cached("thaiwater", f"{API}/flood_road_graph",
                          {"station_id": sid, "date_start": c["study_start"], "date_end": c["study_end"]},
                          name=f"flood_road_{sid}_{c['study_start']}_{c['study_end']}.json", sleep=0.5)
        d = pd.DataFrame(json.loads(body).get("data") or [])
        if d.empty:
            continue
        d["station_id"] = sid
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df.floodroad_datetime)
    df["cm"] = pd.to_numeric(df.floodroad_value, errors="coerce")
    return df[["station_id", "ts", "cm"]]


if __name__ == "__main__":
    st = stations()
    s = series(st)
    out = path("interim") / "explore"
    st.to_parquet(out / "flood_road_stations.parquet", index=False)
    s.to_parquet(out / "flood_road_10min.parquet", index=False)
    valid = s.dropna(subset=["cm"])
    wet = valid[valid.cm >= WET_CM]
    per_st = wet.groupby("station_id").agg(wet_readings=("cm", "size"), max_cm=("cm", "max"))
    res = {"stations": len(st), "stations_with_data": int(valid.station_id.nunique()),
           "readings": len(s), "valid_share": round(s.cm.notna().mean(), 3),
           "stations_wet_ge5cm": len(per_st), "max_cm": float(valid.cm.max()),
           "wet_by_day": {str(k): v for k, v in wet.groupby(wet.ts.dt.date).station_id.nunique().items()},
           "stations_within_1km_of_camera": int((st.cam_dist_m <= NEAR_M).sum()),
           "cams_with_sensor_within_1km": int(st[st.cam_dist_m <= NEAR_M].camera_id.nunique())}

    # traffic when the nearest sensor (≤1 km) is wet vs the same camera-hour-daytype when dry
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    near = st[st.cam_dist_m <= NEAR_M]
    hourly = valid.assign(timestamp=valid.ts.dt.floor("h")).groupby(["station_id", "timestamp"]).cm.max().reset_index()
    hourly = hourly.merge(near[["station_id", "camera_id"]], on="station_id")
    cam_wet = hourly.groupby(["camera_id", "timestamp"]).cm.max().rename("water_cm").reset_index()
    j = ch.merge(cam_wet, on=["camera_id", "timestamp"], how="left")
    j["wet"] = j.water_cm >= WET_CM
    base = j[~j.wet].groupby(["camera_id", "hour", "is_weekend"]).agg(ci_dry=("ci", "mean"), pcu_dry=("pcu", "mean"))
    w = j[j.wet].join(base, on=["camera_id", "hour", "is_weekend"]).dropna(subset=["ci_dry"])
    if len(w):
        from scipy.stats import wilcoxon
        res["wet_camera_hours"] = len(w)
        res["wet_cameras"] = int(w.camera_id.nunique())
        res["ci_wet_minus_dry_mean"] = round((w.ci - w.ci_dry).mean(), 3)
        res["pcu_wet_minus_dry_mean"] = round((w.pcu - w.pcu_dry).mean(), 2)
        res["wilcoxon_p"] = round(wilcoxon(w.ci - w.ci_dry).pvalue, 4) if len(w) >= 10 else None
        res["deep_ge20cm"] = {"n": int((w.water_cm >= 20).sum()),
                              "ci_diff": round((w[w.water_cm >= 20].ci - w[w.water_cm >= 20].ci_dry).mean(), 3)}
        res["examples"] = w.nlargest(6, "water_cm")[["camera_id", "timestamp", "water_cm", "ci", "ci_dry", "precipitation"]].round(2).astype(str).to_dict("records")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
