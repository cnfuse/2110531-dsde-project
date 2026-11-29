"""Probe — overnight live CCTV (city-mean PCU per sweep) vs Longdo Traffic index, same timestamps.

Needs: live_detect.py output + longdo_index.py log. Each live sweep takes ~5–30 min, so frames are
binned to 30 minutes and matched to the mean Longdo index in that bin. Only cameras present in
every bin are kept so the city mean is not driven by which cameras answered.
"""
import json

import pandas as pd
from scipy.stats import spearmanr

from src.config import path
from src.explore.common import cache_dir

BIN = "30min"

if __name__ == "__main__":
    live = pd.read_parquet(path("interim") / "explore" / "live_detections.parquet")
    live["bin"] = live.timestamp.dt.floor(BIN)
    per = live.groupby(["bin", "camera_id"]).pcu.mean().unstack()
    full = per.dropna(axis=1, thresh=int(0.8 * len(per)))
    city = full.mean(axis=1).rename("cctv_pcu")
    lg = pd.read_json(cache_dir("longdo") / "index_log.jsonl", lines=True)
    lg["bin"] = pd.to_datetime(lg.time, unit="s", utc=True).dt.tz_convert("Asia/Bangkok").dt.tz_localize(None).dt.floor(BIN)
    li = lg.groupby("bin")["index"].mean().rename("longdo_index")
    j = pd.concat([city, li], axis=1).dropna()
    res = {"bins": len(j), "cameras_kept": full.shape[1],
           "spearman": round(spearmanr(j.cctv_pcu, j.longdo_index).statistic, 3) if len(j) > 4 else None,
           "table": {str(k): v for k, v in j.round(2).to_dict("index").items()}}
    j.to_csv(path("interim") / "explore" / "live_vs_longdo.csv")
    print(json.dumps(res, indent=1))
