"""Probe — road-safety data around the cameras.

BMA `bkk_accident_risk` (50 accident-risk spots 2568, with ThaiRSC/iTIC 2566 accident counts) and
`ced0065` (motorcycles on footpaths caught by AI CCTV) vs our violation candidates for cameras 11–186
(reports/violations_cam11-186.csv) and traffic level.
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import ROOT, path
from src.explore.common import cache_dir, cameras, haversine_m

NEAR_M = 500


def risk_points() -> pd.DataFrame:
    x = pd.read_excel(cache_dir("ckan") / "bkk_accident_risk" / "-2568.xlsx")
    x["accidents"] = pd.to_numeric(x.ThaiRSC_2566, errors="coerce").fillna(0) + pd.to_numeric(x.iTIC_2566, errors="coerce").fillna(0)
    x["lat"], x["lon"] = pd.to_numeric(x.Latitude, errors="coerce"), pd.to_numeric(x.Longitude, errors="coerce")
    return x.dropna(subset=["lat", "lon"])


if __name__ == "__main__":
    cams, rp = cameras(), risk_points()
    d = haversine_m(cams.latitude.values[:, None], cams.longitude.values[:, None], rp.lat.values[None], rp.lon.values[None])
    cams["risk_nearest_m"] = d.min(axis=1)
    cams["risk_accidents_near"] = (np.where(d <= NEAR_M, rp.accidents.values[None], 0)).sum(axis=1)
    v = pd.read_csv(ROOT / "reports" / "violations_cam11-186.csv")
    vc = v.groupby(["camera_id", "violation"]).size().unstack(fill_value=0)
    ch = pd.read_parquet(path("processed") / "camera_hourly.parquet").groupby("camera_id").pcu.mean()
    df = cams.set_index("camera_id").join(ch).join(vc)
    sub = df[df.index.isin(vc.index)].fillna(0)
    res = {"risk_points": len(rp), "cams_within_500m": int((df.risk_nearest_m <= NEAR_M).sum()),
           "spearman_pcu_vs_risk_accidents": round(spearmanr(df.pcu, df.risk_accidents_near).statistic, 3),
           "violation_types": vc.columns.tolist(), "cams_with_violation_scan": len(sub)}
    for col in vc.columns:
        res[f"spearman_{col}_vs_risk_dist"] = round(spearmanr(sub[col], sub.risk_nearest_m).statistic, 3)
    res["near_risk_cameras"] = df[df.risk_nearest_m <= NEAR_M][["location", "risk_nearest_m", "risk_accidents_near"]].round(0).reset_index().to_dict("records")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
