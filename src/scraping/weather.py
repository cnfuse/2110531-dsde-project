"""Source 3 — Open-Meteo historical archive: hourly rain/temperature on a grid over the camera area.

Each grid point is cached as JSON; outputs data/processed/weather_hourly.parquet.
"""
import json

import numpy as np
import pandas as pd
import requests

from src.config import load_config, path, resolve


def grid_points() -> list[tuple[float, float]]:
    cfg = load_config()["weather"]
    cams = pd.read_parquet(path("processed") / "cameras.parquet")
    n = cfg["grid_size"]
    lats = np.linspace(cams.latitude.min(), cams.latitude.max(), n).round(3)
    lons = np.linspace(cams.longitude.min(), cams.longitude.max(), n).round(3)
    return [(la, lo) for la in lats for lo in lons]


def fetch_point(lat: float, lon: float) -> dict:
    cfg = load_config()["weather"]
    cache_dir = resolve(cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{lat:.3f}_{lon:.3f}_{cfg['start_date']}_{cfg['end_date']}.json"
    if out.exists():
        return json.loads(out.read_text())
    params = {"latitude": lat, "longitude": lon, "start_date": cfg["start_date"], "end_date": cfg["end_date"],
              "hourly": ",".join(cfg["hourly_vars"]), "timezone": load_config()["study_area"]["timezone"]}
    r = requests.get(cfg["url"], params=params, timeout=60)
    r.raise_for_status()
    out.write_text(r.text)
    return r.json()


def build_weather() -> pd.DataFrame:
    frames = []
    for i, (lat, lon) in enumerate(grid_points()):
        h = fetch_point(lat, lon)["hourly"]
        df = pd.DataFrame(h).rename(columns={"time": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["grid_id"], df["grid_lat"], df["grid_lon"] = i, lat, lon
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.to_parquet(path("processed") / "weather_hourly.parquet", index=False)
    return df


if __name__ == "__main__":
    w = build_weather()
    print(w.groupby(w.timestamp.dt.date).precipitation.agg(["mean", "max"]).round(2))
