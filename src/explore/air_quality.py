"""Probe — air quality vs traffic in the CCTV week.

Air4Thai (PCD, real monitors) history API only goes back to 2026-09-01 → misses the study week.
Open-Meteo Air Quality (CAMS model, ~11 km) does cover it. Test: after removing the hour-of-day
cycle from both series, does city-wide CI still move with NO2 / CO / PM2.5?
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import path
from src.explore.common import cfg, get_cached

VARS = ["pm2_5", "pm10", "nitrogen_dioxide", "carbon_monoxide"]


def fetch(lat=13.76, lon=100.54) -> pd.DataFrame:
    c = cfg()
    body = get_cached("open_meteo_aq", c["openmeteo_aq_url"],
                      {"latitude": lat, "longitude": lon, "hourly": ",".join(VARS),
                       "start_date": c["study_start"], "end_date": c["study_end"], "timezone": "Asia/Bangkok"},
                      name=f"aq_{lat}_{lon}.json")
    h = json.loads(body)["hourly"]
    df = pd.DataFrame(h)
    df["timestamp"] = pd.to_datetime(df.time)
    return df.drop(columns="time")


def air4thai_coverage(station="54t") -> dict:
    """Show that the real monitor network has no history for the study week."""
    c = cfg()
    out = {}
    for d in [c["study_start"], "2026-09-01"]:
        body = get_cached("air4thai", c["air4thai_history_url"],
                          {"stationID": station, "param": "PM25", "type": "hr", "sdate": d, "edate": d, "stime": "00", "etime": "23"},
                          name=f"{station}_{d}.json", verify=False)  # air4thai.com cert chain is incomplete
        out[d] = len(json.loads(body)["stations"][0]["data"])
    return out


if __name__ == "__main__":
    aq = fetch()
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet")
    city = ch.groupby("timestamp").ci.mean().rename("ci").reset_index()
    df = city.merge(aq, on="timestamp")
    df["hour"] = df.timestamp.dt.hour
    res = {"air4thai_rows_per_day": air4thai_coverage(), "n_hours": len(df)}
    for v in VARS:
        raw = spearmanr(df.ci, df[v]).statistic
        resid = spearmanr(df.ci - df.groupby("hour").ci.transform("mean"),
                          df[v] - df.groupby("hour")[v].transform("mean")).statistic
        res[v] = {"raw_rho": round(raw, 3), "hour_adjusted_rho": round(resid, 3)}
    print(json.dumps(res, indent=1))
