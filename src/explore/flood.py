"""Probe — does rain hit traffic harder at cameras near BMA flood-risk points?

Uses BMA `flood_risk26` (216 points; columns named UTM but hold lon/lat) + Traffy flood tickets (E1)
+ hourly rain already in camera_hourly. Paired design as in patterns.py: same camera & hour-of-day,
rain vs dry, then compare the effect between near-flood and far cameras.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from src.config import path
from src.explore.common import cache_dir, cameras, haversine_m

NEAR_M = 1000


def flood_points() -> pd.DataFrame:
    f = cache_dir("ckan") / "flood_risk26" / "flood_risk26.csv"
    for enc in ("utf-8-sig", "cp874"):
        try:
            d = pd.read_csv(f, encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    return d.rename(columns={"UTM_X": "lon", "UTM_Y": "lat"})


def camera_flood_exposure() -> pd.DataFrame:
    cams, fp = cameras(), flood_points()
    d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None], fp.lat.values[None], fp.lon.values[None])
    out = cams[["camera_id"]].copy()
    out["flood_nearest_m"] = d.min(axis=1)
    out[f"flood_pts_{NEAR_M}"] = (d <= NEAR_M).sum(axis=1)
    t = pd.read_parquet(path("interim") / "explore" / "traffy_week.parquet")
    fl = t[t.category == "flood"]
    dt = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None], fl.lat.values[None], fl.lon.values[None])
    out[f"traffy_flood_{NEAR_M}"] = (dt <= NEAR_M).sum(axis=1)
    return out


def rain_effect() -> pd.DataFrame:
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    ch["wet"] = ch.precipitation >= 1.0
    g = ch.groupby(["camera_id", "hour", "is_weekend", "wet"]).ci.mean().unstack("wet").dropna()
    g["d_ci"] = g[True] - g[False]
    return g.groupby("camera_id").d_ci.mean().rename("rain_d_ci").reset_index()


if __name__ == "__main__":
    exp = camera_flood_exposure().merge(rain_effect(), on="camera_id")
    near = exp.flood_nearest_m <= NEAR_M
    res = {
        "n_cams_with_rain_pairs": len(exp),
        "near_flood_cams": int(near.sum()),
        "rain_d_ci_near": round(exp[near].rain_d_ci.mean(), 4),
        "rain_d_ci_far": round(exp[~near].rain_d_ci.mean(), 4),
        "mannwhitney_p": round(mannwhitneyu(exp[near].rain_d_ci, exp[~near].rain_d_ci).pvalue, 4),
        "spearman_dist_vs_effect": round(spearmanr(exp.flood_nearest_m, exp.rain_d_ci).statistic, 3),
        "spearman_traffy_flood_vs_effect": round(spearmanr(exp[f"traffy_flood_{NEAR_M}"], exp.rain_d_ci).statistic, 3),
    }
    # Traffy flood tickets lagged against city rain (people report after the rain)
    t = pd.read_parquet(path("interim") / "explore" / "traffy_week.parquet")
    w = pd.read_parquet(path("processed") / "weather_hourly.parquet").groupby("timestamp").precipitation.mean()
    fl = t[t.category == "flood"].set_index("ts").resample("1h").size().reindex(w.index, fill_value=0)
    res["rain_vs_flood_tickets_lag_h"] = {lag: round(spearmanr(w.values[:-lag or None], fl.values[lag:]).statistic, 3)
                                          for lag in range(0, 7)}
    print(json.dumps(res, ensure_ascii=False, indent=1))
