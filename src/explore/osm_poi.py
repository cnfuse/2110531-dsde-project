"""Probe — OSM land use / POIs around each camera (Overpass).

Question: can what is *around* a camera (schools, malls, markets, transit stations, offices)
explain its traffic level and daily profile? Road features alone did not (reports/lgbm_ablation.txt).
Output: data/interim/explore/camera_poi.parquet + CV test printed.
"""
import json
import time

import numpy as np
import pandas as pd
import requests

from src.config import path
from src.explore.common import cache_dir, cameras, haversine_m

OVERPASS = "https://overpass-api.de/api/interpreter"
GROUPS = {
    "school": ('amenity', ["school", "kindergarten", "college", "university"]),
    "hospital": ('amenity', ["hospital", "clinic"]),
    "market": ('amenity', ["marketplace"]),
    "food": ('amenity', ["restaurant", "cafe", "fast_food", "food_court"]),
    "worship": ('amenity', ["place_of_worship"]),
    "fuel": ('amenity', ["fuel"]),
    "mall": ('shop', ["mall", "department_store", "supermarket"]),
    "shop": ('shop', None),
    "office": ('office', None),
    "rail_station": ('railway', ["station", "halt"]),
    "bus_stop": ('highway', ["bus_stop"]),
    "hotel": ('tourism', ["hotel", "hostel", "guest_house"]),
}
RADII = [300, 800]


def fetch_pois() -> pd.DataFrame:
    f = cache_dir("osm_poi") / "pois.json"
    if not f.exists():
        c = cameras()
        s, w, n, e = c.latitude.min() - .02, c.longitude.min() - .02, c.latitude.max() + .02, c.longitude.max() + .02
        bb = f"({s},{w},{n},{e})"
        parts = "".join(f'nwr["{k}"]{bb};' for k in sorted({k for k, _ in GROUPS.values()}))
        q = f"[out:json][timeout:300];({parts});out center tags;"
        for attempt in range(6):  # overpass-api.de rejects browser-like UAs (406) and is often busy (502/504)
            r = requests.post(OVERPASS, data={"data": q}, headers={"User-Agent": "bkk-fire-routing-student/1.0"}, timeout=400)
            if r.ok:
                break
            time.sleep(30 * (attempt + 1))
        r.raise_for_status()
        f.write_text(r.text)
    rows = []
    for el in json.loads(f.read_text())["elements"]:
        lat = el.get("lat", el.get("center", {}).get("lat"))
        lon = el.get("lon", el.get("center", {}).get("lon"))
        if lat is None:
            continue
        tags = el.get("tags", {})
        for g, (k, vals) in GROUPS.items():
            if k in tags and (vals is None or tags[k] in vals):
                rows.append((g, lat, lon))
    return pd.DataFrame(rows, columns=["group", "lat", "lon"])


def camera_features(pois: pd.DataFrame) -> pd.DataFrame:
    cams = cameras()
    out = cams[["camera_id"]].copy()
    for g, sub in pois.groupby("group"):
        d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None],
                        sub.lat.values[None, :], sub.lon.values[None, :])
        for r in RADII:
            out[f"{g}_{r}"] = (d <= r).sum(axis=1)
        out[f"{g}_nearest_m"] = d.min(axis=1)
    (path("interim") / "explore").mkdir(exist_ok=True)
    out.to_parquet(path("interim") / "explore" / "camera_poi.parquet", index=False)
    return out


def test_link(feat: pd.DataFrame) -> dict:
    """Leave-camera-out: do POI features predict (a) a camera's traffic level, (b) its profile cluster?"""
    from scipy.stats import spearmanr
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.model_selection import cross_val_score, cross_val_predict, KFold

    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    wd = ch[~ch.is_weekend]
    lvl = ch.groupby("camera_id").pcu.mean().rename("pcu")
    # profile shape: weekday CI at 7-9 vs 16-18 vs 11-13
    prof = wd.pivot_table(index="camera_id", columns="hour", values="ci")
    shape = pd.DataFrame({"am_minus_pm": prof[[7, 8, 9]].mean(1) - prof[[16, 17, 18]].mean(1),
                          "midday_minus_pm": prof[[11, 12, 13]].mean(1) - prof[[16, 17, 18]].mean(1)})
    clus = pd.read_parquet(path("processed") / "camera_clusters.parquet").set_index("camera_id")
    df = feat.set_index("camera_id").join(lvl).join(shape).join(clus.iloc[:, :1].rename(columns=lambda _: "cluster")).dropna()
    X = df[[c for c in feat.columns if c != "camera_id"]].values
    kf = KFold(5, shuffle=True, random_state=0)
    res = {}
    for tgt in ["pcu", "am_minus_pm", "midday_minus_pm"]:
        y = df[tgt].values
        pred = cross_val_predict(RandomForestRegressor(300, min_samples_leaf=5, random_state=0), X, y, cv=kf)
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        res[f"r2_{tgt}"] = round(r2, 3)
    acc = cross_val_score(RandomForestClassifier(300, min_samples_leaf=3, random_state=0), X, df.cluster.astype(str), cv=kf)
    res["cluster_acc"] = round(acc.mean(), 3)
    res["cluster_majority_baseline"] = round(df.cluster.value_counts(normalize=True).iloc[0], 3)
    corr = {}
    for t in ["pcu", "am_minus_pm", "midday_minus_pm"]:
        rs = {c: spearmanr(df[c], df[t]).statistic for c in df.columns if c.endswith("_800")}
        top = sorted(rs.items(), key=lambda kv: -abs(kv[1]))[:4]
        corr[t] = {k: round(v, 2) for k, v in top}
    res["top_spearman"] = corr
    res["n_cameras"] = len(df)
    return res


if __name__ == "__main__":
    pois = fetch_pois()
    print(pois.group.value_counts())
    feat = camera_features(pois)
    print(json.dumps(test_link(feat), ensure_ascii=False, indent=1))
