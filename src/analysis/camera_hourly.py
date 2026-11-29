"""Aggregate per-image detections to camera x date x hour and add a congestion index + rain.

Congestion index (CI) = mean hourly PCU / the camera's own 95th-percentile hourly PCU.
Raw counts depend on zoom/angle of each camera; CI makes cameras comparable (0 = empty, ~1 = this
camera's usual peak), which is what the LightGBM model learns and the routing uses.

Output: data/processed/camera_hourly.parquet
"""
import numpy as np
import pandas as pd

from src.config import load_config, path, resolve


def load_detections() -> pd.DataFrame:
    cfg = load_config()
    final = resolve(cfg["vision"]["detections_file"])
    if final.exists():
        return pd.read_parquet(final)
    print(f"[warn] {final.name} (fine-tuned) not found -> using COCO baseline detections")
    return pd.read_parquet(resolve(cfg["analysis"]["baseline_detections_file"]))


def nearest_grid(cams: pd.DataFrame, weather: pd.DataFrame) -> pd.Series:
    grid = weather[["grid_id", "grid_lat", "grid_lon"]].drop_duplicates()
    d = (cams.latitude.values[:, None] - grid.grid_lat.values) ** 2 + \
        (cams.longitude.values[:, None] - grid.grid_lon.values) ** 2
    return pd.Series(grid.grid_id.values[d.argmin(1)], index=cams.camera_id)


def build() -> pd.DataFrame:
    cfg = load_config()["analysis"]
    det = load_detections()
    det["timestamp"] = pd.to_datetime(det["timestamp"])
    det["date"] = det["timestamp"].dt.date
    det["hour"] = det["timestamp"].dt.hour
    h0, h1 = load_config()["routing"]["hours"]
    det = det[det["hour"].between(h0, h1)]  # 21:00 has only the last frame of each day

    agg = det.groupby(["camera_id", "date", "hour"], as_index=False).agg(
        pcu=("pcu", "mean"), n_total=("n_total", "mean"), n_car=("n_car", "mean"),
        n_motorcycle=("n_motorcycle", "mean"), n_bus=("n_bus", "mean"), n_truck=("n_truck", "mean"),
        occupancy=("occupancy", "mean"), n_images=("pcu", "size"), model=("model", "first"))

    ref = agg.groupby("camera_id")["pcu"].quantile(cfg["ci_ref_quantile"]).rename("pcu_ref")
    agg = agg.join(ref, on="camera_id")
    agg["ci"] = (agg["pcu"] / agg["pcu_ref"].replace(0, np.nan)).clip(0, cfg["ci_clip"]).fillna(0)

    ts = pd.to_datetime(agg["date"].astype(str)) + pd.to_timedelta(agg["hour"], unit="h")
    agg["weekday"] = ts.dt.day_of_week
    agg["is_weekend"] = agg["weekday"] >= 5

    weather = pd.read_parquet(path("processed") / "weather_hourly.parquet")
    cams = pd.read_parquet(path("processed") / "cameras.parquet")
    agg["grid_id"] = agg["camera_id"].map(nearest_grid(cams, weather))
    agg["timestamp"] = ts
    agg = agg.merge(weather[["grid_id", "timestamp", "precipitation", "temperature_2m"]],
                    on=["grid_id", "timestamp"], how="left")
    agg["is_raining"] = agg["precipitation"] >= 0.5
    agg = agg.merge(cams[["camera_id", "latitude", "longitude", "location", "location_en"]], on="camera_id")

    agg.to_parquet(resolve(cfg["camera_hourly_file"]), index=False)
    return agg


if __name__ == "__main__":
    df = build()
    print(len(df), "camera-hours, model:", df["model"].unique())
    print(df.groupby("hour")[["pcu", "ci"]].mean().round(2).T)
